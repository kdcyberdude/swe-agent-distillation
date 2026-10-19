"""Prefetch byte proof for local4/global5/local6 with one compressed cache.

Fresh same-single-product full decoder controls on represented embedding-row
inputs, all checkpoint scales, natural32212 and dense incoming731. Two passes
exercise reset and debug-then-nondebug QKV reuse. No model speed admission.
"""
import argparse
from pathlib import Path
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_checkpoint_scalar_probe as canonical
    from . import large_sft_host_prefetch as candidate
except ImportError:
    import large_sft_checkpoint_scalar_probe as canonical
    import large_sft_host_prefetch as candidate

parent=canonical.stage.parent


def save_difference(output,report,label,actual,expected):
    from safetensors.torch import save_file
    path=output/(label+'.safetensors');assert not path.exists()
    save_file(dict(actual=actual.detach().cpu().contiguous(),expected=expected.detach().cpu().contiguous()),str(path))
    report['first_divergence']=dict(path=str(path),sha256=parent.base.sha(path))


def reset(execution,total,positions):
    for layer in execution.layers:
        if layer.index%6!=5:layer.verify_native_base=False
    execution.reset(total,positions)


SEAMS=[
    ("for index in (0,1,2) for name,p", "for index in (4,5,6) for name,p"),
    ('assert len(selected)==12','assert len(selected)==10'),
    ("positions=policy.text_model.rotary_emb(root,torch.arange(total,device='cuda')[None,:],'sliding_attention')",
     "positions={kind:policy.text_model.rotary_emb(root,torch.arange(total,device='cuda')[None,:],name)\n"
     "        for kind,name in ((False,'sliding_attention'),(True,'full_attention'))}"),
    ("schema='large_sft_token_stage_bytes_v1'","schema='large_sft_host_prefetch_mixed_stage_bytes_v1'"),
    ('execution=_stage.Stage(torch,policy,(0,1,2),native,total,{False:positions})',
     'execution=_stage.Stage(torch,policy,(4,5,6),native,total,positions,GPU_MLP=(6,),verify_native_base=True)'),
    ('weights.binding(owner,[0,1,2],4*2**30,enabled=True)',
     'weights.binding(owner,[4,5,6],4*2**30,enabled=True)'),
    ('if attempt:execution.reset(total,{False:positions})','if attempt:_reset(execution,total,positions)'),
    ('bits=torch.equal(actual.view(torch.int16),expected.view(torch.int16))',
     'bits=torch.equal(actual.view(torch.int16),expected.view(torch.int16));finite=bool(torch.isfinite(actual).all())'),
    ('all_output_bytes=bits))','all_output_bytes=bits,finite=finite))'),
    ("publish();assert bits,'Full versus token layer output bytes differ'",
     "if not (bits and finite):_save_difference(output,report,f'attempt{attempt}_forward_{start}',actual,expected)\n"
     "                    publish();assert bits and finite,'Full versus prefetched output differs or is nonfinite'"),
    ('bits=torch.equal(gx.view(torch.int16),expected.view(torch.int16))',
     'bits=torch.equal(gx.view(torch.int16),expected.view(torch.int16));finite=bool(torch.isfinite(gx).all())'),
    ('all_input_gradient_bytes=bits))','all_input_gradient_bytes=bits,finite=finite))'),
    ("publish();assert bits,'Full versus token layer input-gradient bytes differ'",
     "if not (bits and finite):_save_difference(output,report,f'attempt{attempt}_backward_{start}',gx,expected)\n"
     "                publish();assert bits and finite,'Full versus prefetched input gradient differs or is nonfinite'"),
    ('parameter_checks.append(dict(name=name,all_gradient_bytes=torch.equal(actual.view(torch.int16),expected.view(torch.int16))))',
     "bits=torch.equal(actual.view(torch.int16),expected.view(torch.int16));finite=bool(torch.isfinite(actual).all())\n"
     "                if not (bits and finite):_save_difference(output,report,f'attempt{attempt}_LoRA_{name}',actual,expected)\n"
     "                parameter_checks.append(dict(name=name,all_gradient_bytes=bits,finite=finite))"),
    ("assert all(row['all_gradient_bytes'] for row in parameter_checks)",
     "assert len(parameter_checks)==10 and all(row['all_gradient_bytes'] and row['finite'] for row in parameter_checks)"),
    ("            report['execution']=execution.finish()",
     "            path=output/f'attempt{attempt}_LoRA_gradients.safetensors'\n"
     "            save_file({name:value.cpu().contiguous() for (name,_),value in zip(selected,accumulated)},str(path))\n"
     "            report.setdefault('candidate_LoRA_gradients',[]).append(dict(attempt=attempt,path=str(path),sha256=base.sha(path)))\n"
     "            report['execution']=execution.finish()"),
    ('signal.alarm(300)','signal.alarm(240)'),
    ("TimeoutError('300second native token layer screen')","TimeoutError('240second mixed decoder prefetch proof')"),
]


def source():
    original=canonical.stage.source();changed=original
    for before,after in SEAMS:
        assert changed.count(before)==1,(before,changed.count(before))
        changed=changed.replace(before,after,1)
    inverse=changed
    for before,after in reversed(SEAMS):inverse=inverse.replace(after,before,1)
    assert inverse==original,'Original controls, arithmetic, query traversal and byte gates retained'
    return changed


def probe_run(plan,output):
    namespace={**vars(parent),'_stage':SimpleNamespace(Stage=candidate.Stage),
        '_save_difference':save_difference,'_reset':reset,'__doc__':__doc__}
    exec(compile(source(),__file__+':mixed_decoder_prefetch','exec'),namespace)
    return namespace['run'](plan,output)


_stage=SimpleNamespace(**{**vars(canonical.stage),'source':source,'run':probe_run,'candidate':candidate,
    'save_difference':save_difference,'reset':reset,'__file__':__file__,'__doc__':__doc__})
_run=FunctionType(canonical.run.__code__,{**vars(canonical),'stage':_stage},'run')


def run(plan,output):return _run(plan,output,'stage')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(parent.base.read(args.plan),args.output)
