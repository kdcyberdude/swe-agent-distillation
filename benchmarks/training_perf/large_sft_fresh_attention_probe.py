"""Original fixed global FP64/zero/word checks, including actual model samples."""
import argparse
import inspect
from pathlib import Path
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_single_bf16_high_probe as parent
    from . import large_sft_fresh_attention_metadata as metadata
except ImportError:
    import large_sft_single_bf16_high_probe as parent
    import large_sft_fresh_attention_metadata as metadata


def actual_errors(torch,manifest,head,reference,metrics):
    from safetensors.torch import load_file
    values=load_file(manifest['actual_model_samples']['path']);assert head in (0,3)
    actual={};group=0 if head==0 else 1
    for name,value in values.items():
        width=8 if name in ('Y','gQ') else 1
        selected=value[group*width:(group+1)*width].cuda()
        actual['actual_model_'+name]=metadata.oracle.operation_errors(torch,selected,reference[name],name)
    return {**metrics,**actual}


SEAMS=[("            report['FP64_checks'][str(head)]=dict(selection=selection,metrics=metrics,",
    "            metrics=_actual_errors(torch,manifest,head,reference,metrics)\n            report['FP64_checks'][str(head)]=dict(selection=selection,metrics=metrics,"),
    ("schema='large_sft_single_bf16_token_frame_v1'","schema='large_sft_fresh_actual_global47_FP64_v1'")]


def source():
    # The parent's function was compiled from the unchanged single-token proof.
    original=parent.parent.source();changed=original
    for before,after in SEAMS:
        assert changed.count(before)==1;changed=changed.replace(before,after,1)
    inverse=changed
    for before,after in reversed(SEAMS):inverse=inverse.replace(after,before,1)
    assert inverse==original
    return changed


def validate_plan(plan):
    original=inspect.getsource(parent.validate_plan)
    before="plan['layer'] not in (5,59)";after="plan['layer']!=47"
    assert original.count(before)==1
    changed=original.replace(before,after,1);assert changed.replace(after,before,1)==original
    namespace=dict(parent.validate_plan.__globals__)
    exec(compile(changed,__file__+':same_bounds_policy_global47','exec'),namespace)
    namespace['validate_plan'](plan)
    assert plan['capture_source']['path']==str(Path(metadata.producer.__file__).resolve())
    assert metadata.sha(plan['capture_source']['path'])==plan['capture_source']['sha256']
    return plan


capture=SimpleNamespace(**{**vars(metadata.oracle),'load_diagnostic_metadata':metadata.load_capture})
namespace={**parent.run.__globals__,'capture':capture,'candidate':parent.candidate,'_actual_errors':actual_errors}
exec(compile(source(),__file__+':same_gates_plus_actual_model_samples','exec'),namespace)
run_bound=namespace['run']


def run(plan,output):
    def load(job,layer):
        result=metadata.load_capture(job,layer)
        assert result[0]['lineage']['capture_source']==plan['capture_source']
        return result
    checked=SimpleNamespace(**{**vars(capture),'load_diagnostic_metadata':load})
    return FunctionType(run_bound.__code__,{**run_bound.__globals__,'capture':checked},'run')(plan,output)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(validate_plan(metadata.read(args.plan)),args.output)
