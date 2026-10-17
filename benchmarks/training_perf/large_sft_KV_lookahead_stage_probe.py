"""Three-layer native decoder proof with one shared binding and K/V rings.

Layer1 MLP values reside on GPU; layers0/2 use host records. Reuse the retained
full native stage control only after source/input/reference SHA validation.
Attempt0 checks all reused native bases; attempt1 disables debug recomputation
and still requires every stage output/input/12LoRA-gradient bit. No MFU claim.
"""
import argparse
from pathlib import Path
from types import SimpleNamespace

try:
    from . import large_sft_KV_lookahead_stage as candidate
    from . import large_sft_token_stage_probe as parent
except ImportError:
    import large_sft_KV_lookahead_stage as candidate
    import large_sft_token_stage_probe as parent


class TimedStage(candidate.Stage):
    def __init__(self,*args):
        super().__init__(*args,GPU_MLP=(1,),verify_native_base=True)
        self.events=[];self.iteration=0

    timed=parent.TimedStage.timed

    def forward(self,*args):return self.timed('forward',super().forward,*args)

    def backward(self,*args):return self.timed('backward',super().backward,*args)

    def reset(self,*args):
        super().reset(*args);self.iteration+=1
        for layer in self.layers:
            if layer.index%6!=5:layer.verify_native_base=False

    def finish(self):
        report=super().finish();self.torch.cuda.synchronize()
        report['timings']={phase:dict(calls=sum(1 for i,p,_,_ in self.events if i==self.iteration and p==phase),
            CUDA_seconds=sum(a.elapsed_time(b)/1000 for i,p,a,b in self.events if i==self.iteration and p==phase))
            for phase in ('forward','backward')}
        report['timing_scope']='Operation events include root lookahead H2D/current-stream waits, exclude reference checks/head/loss/optimizer/P2P. Attempt0 includes coldJIT and native debug recomputation; attempt1 disables debug calls. GPU MLP placement differs from old all-host stage control; no isolated speedup or MFU claim.'
        return report


def source():
    before="""        x=root.detach().requires_grad_();expected_y=execution.call(x,0)
        expected_gx,*expected_gp=torch.autograd.grad(expected_y,(x,*parameters),incoming)
        reference=dict(output=expected_y.detach().cpu(),input_gradient=expected_gx.cpu(),
            **{'gradient_'+name:value.cpu() for (name,_),value in zip(selected,expected_gp)})
        reference_path=output/'native_layer_reference.safetensors';save_file(reference,str(reference_path))"""
    after="""        assert report['inputs']['sha256']==_native_control['inputs']['sha256']
        reference_path=Path(_native_control['reference']['path'])
        reference=_load_reference(str(reference_path))
        report['reused_native_control']=_native_control_path"""
    return candidate.parent.stage.fast.local.attention.replace(parent.source(),[
        (before,after,1),('publish();del x,expected_y,expected_gx,expected_gp',
         'publish();assert reference_path.is_file()',1),
        ("schema='large_sft_token_stage_bytes_v1'","schema='large_sft_KV_lookahead_stage_bytes_v1'",1),
    ])


def run(plan,output):
    from safetensors.torch import load_file
    control=parent.parent.base.read(plan['native_control_result'])
    assert control['passed'] and control['complete'] and control['norm_native_reductions'] is False
    assert len(control['LoRA_parameter_checks'])==12 and all(row['all_gradient_bytes'] for row in control['LoRA_parameter_checks'])
    for name,digest in control['source_sha256'].items():assert plan['source_sha256'][name]==digest,name
    for key in ('inputs','reference'):assert parent.parent.base.sha(control[key]['path'])==control[key]['sha256']
    namespace={**vars(parent.parent),'_stage':SimpleNamespace(Stage=TimedStage),'__doc__':__doc__,
        '_native_control':control,'_native_control_path':plan['native_control_result'],'_load_reference':load_file}
    exec(compile(source(),__file__+':native_stage_control_reuse','exec'),namespace)
    namespace['run'](plan,output)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(parent.parent.base.read(args.plan),args.output)
