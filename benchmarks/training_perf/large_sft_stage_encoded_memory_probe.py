"""One critical stage at a time: proxy-input encoded-cache allocator evidence.

Original six-document order, full owned layer range and cache lifetimes; no
transport, head, optimizer, model update, native-quality or MFU credit.
"""
import argparse
from contextlib import ExitStack
from pathlib import Path
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_mixed_six_document_probe as parent
    from . import large_sft_overlap_pipeline as pipeline
    from . import large_sft_encoded_memory_profile as memory
    from . import large_sft_high_BF16_VJP_pipeline as vjp
except ImportError:
    import large_sft_mixed_six_document_probe as parent
    import large_sft_overlap_pipeline as pipeline
    import large_sft_encoded_memory_profile as memory
    import large_sft_high_BF16_VJP_pipeline as vjp

base=pipeline.base
STAGES={0:(9,20),3:(20,29),4:(41,48)}


def cpu_proxy_root(embedding,ids,scale):
    # Match the retained GPU BF16 multiply. A CPU FP32 scalar otherwise uses
    # a different rounding path even though the output is also BF16.
    return embedding.index_select(0,ids).unsqueeze(0)*scale.detach().cpu().to(dtype=embedding.dtype)


def source():
    original=parent.source()
    seams=[
        ('card=plan[\'physical_gpu\'];assert card in (2,5)',
         'card=plan[\'physical_gpu\'];assert card in (0,3,4)'),
        ('signal.alarm(240);began=time.monotonic()',
         "signal.alarm(plan['worker_seconds']);began=time.monotonic()"),
        ("cap=(28 if card==5 else 23)*2**30;external_KV=_memory.slots(plan['mixed_case']['page_mapping'])*8*_memory.PAGE;",
         "cap=(28 if card==0 else 22)*2**30;external_KV=sum(i%6==5 for i in plan['selected_layer_indices'])*_memory.slots(plan['mixed_case']['page_mapping'])*8*_memory.PAGE;"),
        ('for index in (4,5,6) for name,p in policy.text_model.layers[index].named_parameters()',
         "for index in plan['selected_layer_indices'] for name,p in policy.text_model.layers[index].named_parameters()"),
        ('assert len(selected)==10',
         "assert len(selected)==sum(2 if i%6==5 else 4 for i in plan['selected_layer_indices'])"),
    ]
    changed=original
    for before,after in seams:
        assert changed.count(before)==1,before
        changed=changed.replace(before,after,1)
    inverse=changed
    for before,after in reversed(seams):inverse=inverse.replace(after,before,1)
    assert inverse==original,'Canonical checkpoint bootstrap inverse'
    return changed


def operation(scope):
    torch,policy,native,owner,output,report,publish=(scope[k] for k in ('torch','policy','native','owner','output','report','publish'))
    plan=scope['plan'];card=plan['physical_gpu'];indices=plan['selected_layer_indices'];case=plan['mixed_case']
    parameters,selected=scope['parameters'],scope['selected']
    from safetensors import safe_open
    from safetensors.torch import save_file
    roots=[];incoming=[]
    # Keep complete proxy inputs on CPU. Only the current token packet moves
    # to CUDA; retaining all six GPU roots would distort the memory question.
    with safe_open(str(native.BASE/'model.safetensors'),framework='pt',device='cpu') as reader:
        embedding=reader.get_tensor('model.language_model.embed_tokens.weight')
        for doc,example in enumerate(scope['fixture']['examples']):
            ids=torch.tensor(example['input_ids'],dtype=torch.int64)
            value=cpu_proxy_root(embedding,ids,policy.text_model.embed_tokens.embed_scale)
            roots.append(value.contiguous().pin_memory())
            incoming.append((torch.randn(value.shape,generator=torch.Generator(device='cpu').manual_seed(730+doc),dtype=torch.bfloat16)*.001).pin_memory())
    del embedding,value
    assert torch.equal(roots[2].view(torch.int16),scope['root'].detach().cpu().view(torch.int16)), 'CPU proxy differs from original represented document2'
    report['CPU_proxy_document2_matches_original_GPU_root_bytes']=True
    def positions(total):
        proxy=torch.empty((1,1,5376),device='cuda',dtype=torch.bfloat16)
        ids=torch.arange(total,device='cuda')[None,:]
        return {kind:policy.text_model.rotary_emb(proxy,ids,'full_attention' if kind else 'sliding_attention') for kind in (False,True)}
    tables,position_proof=pipeline.training.shared_positions(torch,positions,list(parent.mixed.memory.TOTALS))
    pools={};KV_pools={};GPU_MLP=[i for i in indices if i in pipeline.GPU_MLP]
    stages=[parent.mixed.Stage(torch,policy,indices,native,parent.mixed.memory.TOTALS[doc],tables[doc],pools=pools,KV_pools=KV_pools,
        mapping=case['page_mapping'],host_slots=case['host_slots'],document=doc,GPU_MLP=GPU_MLP,verify_native_base=False) for doc in range(case['contexts'])]
    execution=SimpleNamespace(states=stages,repetition=-1);meter=memory.ACTIVE;assert meter is not None;meter.attach(execution)
    expected=[p for row in stages[0].rows for p in row]
    assert len(expected)==len(parameters) and all(p is q for p,q in zip(expected,parameters))
    report.update(schema='large_sft_stage_encoded_memory_v1',selected_layers=indices,GPU_MLP=GPU_MLP,attempts=[],position_proof=position_proof,
        proxy_inputs=True,transport_executed=False,head_executed=False,optimizer_updates=0,scope=__doc__)
    with ExitStack() as bindings:
        bindings.enter_context(scope['norms'].binding(policy,torch,scope['native_norm'],enabled=True))
        bindings.enter_context(scope['weights'].binding(owner,indices,4*2**30,enabled=True))
        dispatch=bindings.enter_context(vjp.binding(dict(policy=policy,owner=owner,rank=card)))
        for attempt in range(2):
            execution.repetition=attempt
            if attempt:
                for doc,state in enumerate(stages):state.recycle(parent.mixed.memory.TOTALS[doc],tables[doc],doc)
            for site in KV_pools.values():site.begin()
            documents=parent.contexts.Documents(stages);closed=[];finite=[]
            accumulated=[[torch.zeros_like(p) for p in parameters] for _ in range(6)]
            with documents.binding():
                for phase,doc,start,end in parent.memory_probe.operations(case['sequence']):
                    if phase=='forward':
                        if doc not in documents.visits:documents.recycle(min(documents.finished),parent.mixed.memory.TOTALS[doc],tables[doc],doc)
                        with torch.no_grad():value=documents.call(doc,phase,roots[doc][:,start:end].cuda(non_blocking=True),start)
                        finite.append(torch.isfinite(value).all());del value
                    elif phase=='begin_backward':documents.call(doc,phase)
                    elif phase=='backward':
                        gx,*gp=documents.call(doc,phase,start,incoming[doc][:,start:end].cuda(non_blocking=True),parameters)
                        finite.append(torch.isfinite(gx).all())
                        for accumulator,gradient in zip(accumulated[doc],gp):accumulator.add_(gradient)
                        del gx,gp
                    else:
                        assert phase=='finish';closed.append(dict(document=doc,execution=documents.call(doc,phase)))
                        report['memory_progress']=dict(attempt=attempt,finished_document=doc,samples=len(meter.samples),non_record_allocated_upper_bound_bytes=meter.non_record_bound)
                        publish()
            assert [r['document'] for r in closed]==list(range(6))
            assert len(finite)==384 and bool(torch.stack(finite).all())
            assert all(bool(torch.isfinite(value).all()) for row in accumulated for value in row)
            path=output/f'attempt{attempt}_proxy_document_LoRA_gradients.safetensors'
            save_file({f'doc{doc}.'+name:value.cpu().contiguous() for doc in range(6) for (name,_),value in zip(selected,accumulated[doc])},str(path))
            host={str(index):pool.finish() for index,pool in pools.items()};kv={str(index):site.report() for index,site in KV_pools.items()}
            assert all(r['all_slots_released'] and r['acquires']==r['retirements']==192*(attempt+1) for r in host.values())
            assert all(r['live_page_bundles']==r['rolling_mapping_API_calls']==0 for r in kv.values())
            report['attempts'].append(dict(attempt=attempt,documents=closed,host=host,KV=kv,finite=True,selective_VJP=dict(dispatch),gradients=dict(path=str(path),sha256=base.sha(path))))
            publish()
    for state in stages:
        for layer in state.layers:
            if layer.index%6==5:layer.frame.release_alias_views()
    torch.cuda.synchronize()
    for site in KV_pools.values():site.close()
    assert all(site.pages.physical_bytes==0 for site in KV_pools.values())
    report.update(all_external_KV_released=True,selective_VJP=dispatch,unique_host_pool_bytes=sum(pool.values[0].untyped_storage().nbytes() for pool in pools.values()))


_stage=SimpleNamespace(**{**vars(parent._stage),'source':source,'two_documents':operation,'run':parent.probe_run,'__file__':__file__,'__doc__':__doc__})
_run=FunctionType(parent._run.__code__,{**parent._run.__globals__,'stage':_stage},'run')


def validate_plan(plan):
    card=plan['physical_gpu'];assert card in STAGES and plan['selected_layer_indices']==list(range(*STAGES[card]))
    assert plan['updates']==0 and plan['worker_seconds']==360 and plan['host_bound_GiB']==64
    reference=plan['six_document_planning'];assert base.sha(reference['path'])==reference['sha256']
    record=base.read(reference['path'])['records'][1];row=next(r for r in record['stages'] if r['physical_gpu']==card)
    assert plan['mixed_case']==dict(page_mapping=[row['page_mapping'][str(doc)] for doc in range(6)],sequence=row['operation_sequence'],
        physical_bundles=row['peak_live_KV_pages'],host_slots=row['peak_live_host_blocks'],contexts=row['max_document_contexts'])
    assert sum(plan['mixed_case']['host_slots']*1024*(10752+(0 if i in pipeline.GPU_MLP else 48384))*2 for i in plan['selected_layer_indices'])<40*2**30
    reference=plan['selective_VJP_operation_admission'];assert base.sha(reference['path'])==reference['sha256']
    proof=base.read(reference['path']);assert proof['admitted_for_bounded_current_model_screen']
    for name,digest in proof['runtime_source_sha256'].items():assert plan['source_sha256'][name]==digest
    return plan


def run(plan,output):
    import torch
    with memory.Meter(torch).binding() as meter:_run(validate_plan(plan),output,'stage')
    result=base.read(output/'result.json');result['encoded_allocator_memory']=meter.report()
    result['CPU_regression_total']=397;base.write(output/'result.json',result)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(base.read(args.plan),args.output)
