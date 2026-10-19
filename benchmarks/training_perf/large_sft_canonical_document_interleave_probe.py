"""Two canonical local decoder documents behind one native stage binding.

Use actual documents2/1, separate dense represented incoming gradients and
fresh native three-decoder controls. Interleave old backward with new forward
twice, first checking every reused frozen QKV value and then without debug.
Independent raw host storage remains; no shared-slot/model/MFU admission.
"""
import argparse
from contextlib import ExitStack
from pathlib import Path
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_checkpoint_scalar_probe as canonical
    from . import large_sft_lossless_KV_stage as rings
    from . import large_sft_document_stage as documents
except ImportError:
    import large_sft_checkpoint_scalar_probe as canonical
    import large_sft_lossless_KV_stage as rings
    import large_sft_document_stage as documents


def schedule(totals):
    blocks=[[(start,min(total,start+1024)) for start in range(0,total,1024)] for total in totals]
    assert len(blocks)==2 and all(len(row)==32 for row in blocks)
    for start,end in blocks[0]:yield 'forward',0,start,end
    yield 'begin_backward',0,None,None
    for (start,end),(next_start,next_end) in zip(blocks[0][::-1],blocks[1]):
        yield 'backward',0,start,end
        yield 'forward',1,next_start,next_end
    yield 'finish',0,None,None
    yield 'begin_backward',1,None,None
    for start,end in blocks[1][::-1]:yield 'backward',1,start,end
    yield 'finish',1,None,None


def two_documents(scope):
    torch,policy,native,owner,output,report,publish=(scope[key] for key in
        ('torch','policy','native','owner','output','report','publish'))
    parameters,selected=scope['parameters'],scope['selected']
    from safetensors import safe_open
    from safetensors.torch import save_file
    example=scope['fixture']['examples'][1]
    ids=torch.tensor(example['input_ids'],dtype=torch.int64);assert ids.numel()==32101
    with safe_open(str(native.BASE/'model.safetensors'),framework='pt',device='cpu') as reader:
        root=reader.get_tensor('model.language_model.embed_tokens.weight').index_select(0,ids).cuda().unsqueeze(0)
    root=root*policy.text_model.embed_tokens.embed_scale
    incoming=(torch.randn(root.shape,generator=torch.Generator(device='cpu').manual_seed(732),dtype=torch.bfloat16)*.001).cuda()
    roots=[scope['root'],root];incoming_values=[scope['incoming'],incoming]
    totals=[value.shape[1] for value in roots];assert totals==[32212,32101]
    positions=[policy.text_model.rotary_emb(value,torch.arange(total,device='cuda')[None,:],'sliding_attention')
        for value,total in zip(roots,totals)]
    path=output/'represented_document1_inputs.safetensors'
    save_file(dict(root=root.cpu().contiguous(),incoming=incoming.cpu().contiguous()),str(path))
    base=canonical.pipeline.parent.local.base
    expected=scope['plan']['expected_represented_input_sha256']
    assert report['inputs']['sha256']==expected['document0']
    assert base.sha(path)==expected['document1']
    report.update(schema='large_sft_canonical_document_interleave_bytes_v1',document_fixture_indices=[2,1],
        document_tokens=totals,document1_inputs=dict(path=str(path),sha256=base.sha(path)),
        native_references=[],attempts=[],independent_host_storage=True,shared_slot_memory_admitted=False)
    stages=[rings.Stage(torch,policy,(0,1,2),native,total,{False:position},GPU_MLP=(1,),verify_native_base=True)
        for total,position in zip(totals,positions)]
    references=[]
    with ExitStack() as contexts:
        contexts.enter_context(scope['norms'].binding(policy,torch,scope['native_norm'],enabled=True))
        contexts.enter_context(scope['weights'].binding(owner,[0,1,2],4*2**30,enabled=True))
        for document,execution in enumerate(stages):
            with execution.binding():
                x=roots[document].detach().requires_grad_();y=execution.call(x,0)
                gx,*gp=torch.autograd.grad(y,(x,*parameters),incoming_values[document])
            reference=dict(output=y.detach().cpu(),input_gradient=gx.cpu(),
                **{'gradient_'+name:value.cpu() for (name,_),value in zip(selected,gp)})
            path=output/f'native_document{document}_reference.safetensors';save_file(reference,str(path))
            report['native_references'].append(dict(document=document,path=str(path),sha256=base.sha(path)))
            references.append(reference);del x,y,gx,gp
            publish()
        for attempt in range(2):
            if attempt:
                for execution,total,position in zip(stages,totals,positions):
                    for layer in execution.layers:layer.verify_native_base=False
                    execution.reset(total,{False:position})
            execution=documents.Stage(stages)
            accumulated=[[torch.zeros_like(p) for p in parameters] for _ in totals]
            closed=[]
            with execution.binding():
                for phase,document,start,end in schedule(totals):
                    if phase=='forward':
                        with torch.no_grad():actual=execution.call(document,phase,roots[document][:,start:end],start)
                        expected=references[document]['output'][:,start:end].cuda()
                        bits=torch.equal(actual.view(torch.int16),expected.view(torch.int16))
                        finite=bool(torch.isfinite(actual).all())
                        report['checks'].append(dict(attempt=attempt,document=document,phase=phase,start=start,end=end,all_output_bytes=bits,finite=finite))
                        if not (bits and finite):
                            path=output/f'failed_attempt{attempt}_doc{document}_forward_{start}.safetensors'
                            save_file(dict(actual=actual.detach().cpu().contiguous(),expected=expected.cpu().contiguous()),str(path))
                            report['first_divergence']=dict(path=str(path),sha256=base.sha(path))
                        publish();assert bits and finite,'Interleaved canonical decoder output differs or is nonfinite'
                        del actual,expected
                    elif phase=='backward':
                        gx,*gp=execution.call(document,phase,start,incoming_values[document][:,start:end],parameters)
                        expected=references[document]['input_gradient'][:,start:end].cuda()
                        bits=torch.equal(gx.view(torch.int16),expected.view(torch.int16))
                        finite=bool(torch.isfinite(gx).all())
                        report['checks'].append(dict(attempt=attempt,document=document,phase=phase,start=start,end=end,all_input_gradient_bytes=bits,finite=finite))
                        if not (bits and finite):
                            path=output/f'failed_attempt{attempt}_doc{document}_backward_{start}.safetensors'
                            save_file(dict(actual=gx.detach().cpu().contiguous(),expected=expected.cpu().contiguous()),str(path))
                            report['first_divergence']=dict(path=str(path),sha256=base.sha(path))
                        publish();assert bits and finite,'Interleaved canonical decoder input gradient differs or is nonfinite'
                        for accumulator,gradient in zip(accumulated[document],gp):accumulator.add_(gradient)
                        del gx,gp,expected
                    elif phase=='begin_backward':execution.call(document,phase)
                    else:
                        assert phase=='finish'
                        closed.append(dict(document=document,execution=execution.call(document,phase)))
            checks=[]
            path=output/f'attempt{attempt}_document_LoRA_gradients.safetensors'
            save_file({f'doc{doc}.'+name:value.cpu().contiguous() for doc in range(2)
                for (name,_),value in zip(selected,accumulated[doc])},str(path))
            report.setdefault('candidate_LoRA_gradients',[]).append(dict(attempt=attempt,path=str(path),sha256=base.sha(path)))
            for document in range(2):
                for (name,_),actual in zip(selected,accumulated[document]):
                    expected=references[document]['gradient_'+name].cuda()
                    bits=torch.equal(actual.view(torch.int16),expected.view(torch.int16))
                    checks.append(dict(document=document,name=name,all_gradient_bytes=bits,finite=bool(torch.isfinite(actual).all())))
            report['LoRA_parameter_checks']=checks;publish()
            assert all(row['all_gradient_bytes'] and row['finite'] for row in checks),'Interleaving changed separate document BF16 LoRA gradients'
            assert len(checks)==24 and [row['document'] for row in closed]==[0,1]
            for row in closed:
                for layer in row['execution']['layers']:
                    proof=layer['native_QKV_lookahead'];cache=layer['value_cache']
                    assert proof['base_debug_native_checks']==(93 if attempt==0 else 0)
                    assert proof['prepares']==31 and proof['base_captures']==proof['base_hits']==93
                    assert proof['extra_root_events_joined'] and proof['fresh_base_outputs']==3
                    assert cache['lossless_GPU_MLP']==(layer['index']==1) and cache['closed']
                    assert cache['GPU_MLP_encoded_remaining_bytes']==cache['GPU_MLP_encoded_remaining_blocks']==0
            report['attempts'].append(dict(attempt=attempt,documents=closed,LoRA_parameter_checks=checks,
                actual_schedule=list(schedule(totals)),all_separate_document_gradients_exact=True))
            publish()
    assert len(report['checks'])==256 and len(report['attempts'])==2
    report['two_document_stage_bindings_restored']=True


def source_parts():
    original=canonical.stage.source()
    begin=original.index('    execution=_stage.Stage(')
    end=original.index('    assert torch.cuda.max_memory_allocated()<=cap',begin)
    return original,original[begin:end]


def source():
    original,removed=source_parts()
    assert original.count(removed)==1
    changed=original.replace(removed,'    _two_documents({**globals(),**locals()})\n',1)
    assert changed.replace('    _two_documents({**globals(),**locals()})\n',removed,1)==original
    changed=changed.replace("TimeoutError('300second native token layer screen')","TimeoutError('240second two-document canonical screen')",1)
    assert changed.count('signal.alarm(300)')==1
    return changed.replace('signal.alarm(300)','signal.alarm(240)',1)


def probe_run(plan,output):
    namespace={**vars(parent),'_two_documents':two_documents,'__doc__':__doc__}
    exec(compile(source(),__file__+':canonical_two_document_bootstrap','exec'),namespace)
    return namespace['run'](plan,output)


_stage=SimpleNamespace(**{**vars(canonical.stage),'source':source,'run':probe_run,
    'two_documents':two_documents,'__file__':__file__,'__doc__':__doc__})
_run=FunctionType(canonical.run.__code__,{**vars(canonical),'stage':_stage},'run')


def run(plan,output):return _run(plan,output,'stage')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(canonical.pipeline.parent.local.base.read(args.plan),args.output)
