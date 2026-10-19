"""Six-document training dispatch using admitted mixed states and wire order.

The original worker owns objective scaling, reduction, clipping and AdamW.
This module replaces only its serialized decoder/head/transport loop.
"""
import time

try:
    from . import large_sft_shared_mixed_stage as mixed
    from . import large_sft_six_document_states as contexts
    from . import large_sft_overlap_wire_runtime as wire
except ImportError:
    import large_sft_shared_mixed_stage as mixed
    import large_sft_six_document_states as contexts
    import large_sft_overlap_wire_runtime as wire


def shared_positions(torch,positions,lengths):
    """Admit shared prefix views only after native generation is byte-exact."""
    longest=max(lengths);tables=positions(longest);checks=[]
    assert set(tables)=={False,True}
    assert all(len(pair)==2 for pair in tables.values())
    for repetition in range(3):
        for document,total in enumerate(lengths):
            native=positions(total)
            for kind in (False,True):
                for component,(actual,full) in enumerate(zip(native[kind],tables[kind])):
                    expected=full[:,:total]
                    assert actual.shape==expected.shape and actual.dtype==expected.dtype
                    assert torch.equal(actual.view(torch.uint8),expected.view(torch.uint8)),'Native RoPE prefixes differ; shared tables not admitted'
                    checks.append(dict(repetition=repetition,document=document,global_attention=kind,
                        component=component,elements=actual.numel(),all_bytes=True))
            del native,actual,expected
    views=[{kind:tuple(value[:,:total] for value in tables[kind]) for kind in (False,True)} for total in lengths]
    return views,dict(native_generation_checks=checks,all_prefix_bytes_exact=True,
        physical_bytes=sum(v.numel()*v.element_size() for pair in tables.values() for v in pair),
        native_call_order='maximum once, then original six-document order for each of three updates')


class Overlap:
    def __init__(self,torch,dist,policy,native,indices,stage,compiled,case,positions,GPU_MLP):
        self.torch,self.policy=torch,policy;self.stage=stage;self.case=case
        self.positions,self.position_proof=shared_positions(torch,positions,list(mixed.memory.TOTALS))
        self.pools={};self.KV_pools={};self.events=[];self.repetition=-1
        self.states=[mixed.Stage(torch,policy,indices,native,mixed.memory.TOTALS[document],self.positions[document],
            pools=self.pools,KV_pools=self.KV_pools,mapping=case['page_mapping'],host_slots=case['host_slots'],
            document=document,GPU_MLP=GPU_MLP,verify_native_base=False) for document in range(case['contexts'])]
        self.runtime=wire.Runtime(torch,dist,compiled,stage)

    def timed(self,phase,document,start,end,operation,*args):
        first=self.torch.cuda.Event(enable_timing=True);last=self.torch.cuda.Event(enable_timing=True)
        first.record();before=time.monotonic();result=operation(*args);after=time.monotonic();last.record()
        self.events.append(dict(phase=phase,document=document,start=start,end=end,
            CPU_start_monotonic_seconds=before,CPU_stop_monotonic_seconds=after,events=(first,last)))
        return result

    def execute(self,scope):
        torch,policy=self.torch,self.policy
        repetition=scope['repetition'];assert repetition==self.repetition+1;self.repetition=repetition
        lengths=scope['lengths'];assert lengths==list(mixed.memory.TOTALS)
        if repetition:
            for document,state in enumerate(self.states):
                self.timed('reset',document,0,lengths[document],state.recycle,
                    lengths[document],self.positions[document],document)
        for site in self.KV_pools.values():site.begin()
        documents=contexts.Documents(self.states);closed=[];losses=[]
        ids=[torch.tensor(example['input_ids'],device=self.runtime.device,dtype=torch.int64) for example in scope['examples']]
        final_states={};final_gradients={};first_gradient=[True]*6
        head_storage=dict(peak_bytes=0,peak_live_tensors=0)
        if self.stage==5:scope['report'].setdefault('head_storage_by_update',[]).append(head_storage)
        parameters=[p for _,p,_ in scope['local_rows']]
        expected_parameters=[p for row in self.states[0].rows for p in row]
        assert len(parameters)==len(expected_parameters) and all(p is q for p,q in zip(parameters,expected_parameters))

        def compute(row,incoming):
            scope['report']['active_overlap_compute']=dict(repetition=repetition,**row)
            document=row['document'];start,end=row['start'],row['end'];total=lengths[document]
            if row['phase']=='F':
                if document not in documents.visits:
                    assert start==0 and documents.finished
                    self.timed('reset',document,0,total,documents.recycle,min(documents.finished),
                        total,self.positions[document],document)
                if self.stage==0:
                    assert incoming is None
                    with torch.no_grad():incoming=policy.text_model.embed_tokens(ids[document][start:end][None,:])
                with torch.no_grad():hidden=self.timed('forward',document,start,end,documents.call,document,'forward',incoming,start)
                if self.stage<5:return hidden
                if start==0:
                    assert not final_states and set(final_gradients)<={document-1}
                    final_states[document]=torch.empty((1,total,5376),device=self.runtime.device,dtype=torch.bfloat16)
                    live=list(final_states.values())+list(final_gradients.values())
                    head_storage['peak_bytes']=max(head_storage['peak_bytes'],sum(value.numel()*value.element_size() for value in live))
                    head_storage['peak_live_tensors']=max(head_storage['peak_live_tensors'],len(live))
                    assert len(live)<=len(self.states)
                final_states[document][:,start:end].copy_(hidden);del hidden
                if end==total:
                    assert not final_gradients,'Previous head gradient must finish before the next full head'
                    def head():
                        with torch.enable_grad():
                            states=final_states.pop(document).detach().requires_grad_()
                            normalized=policy.text_model.norm(states)[0]
                            target_positions=torch.arange(scope['examples'][document]['loss_start'],total,device=self.runtime.device)
                            logprobs=scope['old'].resum.selected_logprobs(normalized,policy.lm_head,ids[document],target_positions,
                                chunk_size=128,softcap=policy.text_model.config.final_logit_softcapping)
                            loss=-logprobs.sum()*6/2027
                            final_gradient,=torch.autograd.grad(loss,states)
                        assert bool(torch.isfinite(loss));losses.append(float(loss.detach())/6)
                        return final_gradient
                    final_gradients[document]=self.timed('head',document,0,total,head)
                return None
            assert row['phase']=='B'
            if end==total:documents.call(document,'begin_backward')
            if self.stage==5:
                assert incoming is None;incoming=final_gradients[document][:,start:end]
            outgoing,*gradients=self.timed('backward',document,start,end,documents.call,document,'backward',start,incoming,parameters)
            assert len(gradients)==len(parameters)
            for (name,p,_),gradient in zip(scope['local_rows'],gradients):
                assert gradient.shape==p.shape and gradient.dtype==torch.bfloat16
                scope['slots'][document][name].copy_(gradient) if first_gradient[document] else scope['slots'][document][name].add_(gradient)
            first_gradient[document]=False;del gradients
            if start==0:
                closed.append(dict(document=document,execution=documents.call(document,'finish')))
                if self.stage==5:del final_gradients[document]
            return outgoing if self.stage else None

        with documents.binding():transport=self.runtime.execute(compute)
        del scope['report']['active_overlap_compute']
        assert [row['document'] for row in closed]==list(range(6)) and first_gradient==[False]*6
        assert not final_states and not final_gradients and len(losses)==(6 if self.stage==5 else 0)
        host={str(index):pool.finish() for index,pool in self.pools.items()}
        kv={str(index):site.report() for index,site in self.KV_pools.items()}
        for row in host.values():
            assert row['acquires']==row['retirements']==192*(repetition+1) and row['peak_live_slots']==self.case['host_slots'] and row['all_slots_released']
        for row in kv.values():
            assert row['acquires']==row['releases']==96*(repetition+1) and row['live_page_bundles']==row['rolling_mapping_API_calls']==0
        scope['report'].setdefault('overlap_lifetimes',[]).append(dict(repetition=repetition,transport=transport,host=host,KV=kv))
        return closed,losses

    def collect(self,repetition):
        assert repetition==self.repetition
        rows=[]
        for record in self.events:
            first,last=record['events'];assert first.query() and last.query()
            rows.append({**{k:v for k,v in record.items() if k!='events'},'CUDA_stream_span_seconds':first.elapsed_time(last)/1000})
        self.events.clear()
        counts={phase:sum(row['phase']==phase for row in rows) for phase in ('forward','backward','reset','head')}
        assert counts==dict(forward=192,backward=192,reset=6-(len(self.states) if repetition==0 else 0),head=6 if self.stage==5 else 0)
        return dict(repetition=repetition,counts=counts,samples=rows)

    def close(self):
        assert self.repetition==2 and not self.events
        for state in self.states:
            for layer in state.layers:
                if layer.index%6==5:layer.frame.release_alias_views()
        self.torch.cuda.synchronize()
        for site in self.KV_pools.values():site.close()
        assert all(site.pages.physical_bytes==0 for site in self.KV_pools.values())
        return dict(all_external_KV_resources_released=True,all_document_bindings_restored=True)
