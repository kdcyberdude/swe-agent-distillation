"""Three complete native decoder layers versus cached token stage execution.

Natural32212 local0..2 with actual embedding rows, dense retained incoming,
nonzero operation-only LoRA B, original layer formulas and frozen VJPs.
Require all stage Y/input/12LoRA-gradient bytes with one shared binding.
This checks inter-layer propagation, not distributed training or MFU.
"""
import argparse
import inspect
from pathlib import Path
from types import SimpleNamespace

try:
    from . import large_sft_local_token_layer_probe as parent
    from . import large_sft_token_stage as stage
except ImportError:
    import large_sft_local_token_layer_probe as parent
    import large_sft_token_stage as stage


def source():
    source=stage.fast.local.attention.replace(inspect.getsource(parent.run),[
        ("selected=[(name,p) for name,p in policy.text_model.layers[0].named_parameters() if p.requires_grad]",
         "selected=[(f'layer{index}.'+name,p) for index in (0,1,2) for name,p in policy.text_model.layers[index].named_parameters() if p.requires_grad]",1),
        ('assert len(selected)==4','assert len(selected)==12',1),
        ("schema='large_sft_local_token_layer_bytes_v1'","schema='large_sft_token_stage_bytes_v1'",1),
        ('execution=layer.Layer(torch,policy,0,native,total,positions)',
         'execution=_stage.Stage(torch,policy,(0,1,2),native,total,{False:positions})',1),
        ('weights.binding(owner,[0],4*2**30,enabled=True)',
         'weights.binding(owner,[0,1,2],4*2**30,enabled=True)',1),
    ])
    begin=source.index('        with torch.no_grad():\n            for start in range(0,total,1024):')
    end=source.index("        report['execution']=execution.finish()",begin)
    end=source.index('\n',end)+1
    original=source[begin:end]
    repeated="        report['attempts']=[]\n        for attempt in range(2):\n"
    repeated+="            if attempt:execution.reset(total,{False:positions})\n"
    repeated+=''.join('    '+line if line.strip() else line for line in original.splitlines(keepends=True))
    repeated+="            report['attempts'].append(dict(attempt=attempt,execution=report['execution'],LoRA_parameter_checks=parameter_checks))\n"
    changed=source[:begin]+repeated+source[end:]
    assert changed.replace(repeated,original,1)==source
    return changed


class TimedStage(stage.Stage):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self.events=[];self.iteration=0

    def timed(self,phase,operation,*args):
        start=self.torch.cuda.Event(enable_timing=True);end=self.torch.cuda.Event(enable_timing=True)
        start.record();result=operation(*args);end.record()
        self.events.append((self.iteration,phase,start,end))
        return result

    def forward(self,*args):return self.timed('forward',super().forward,*args)

    def backward(self,*args):return self.timed('backward',super().backward,*args)

    def reset(self,*args):super().reset(*args);self.iteration+=1

    def finish(self):
        report=super().finish();self.torch.cuda.synchronize()
        report['timings']={phase:dict(calls=sum(1 for i,p,_,_ in self.events if i==self.iteration and p==phase),
            CUDA_seconds=sum(a.elapsed_time(b)/1000 for i,p,a,b in self.events if i==self.iteration and p==phase))
            for phase in ('forward','backward')}
        report['timing_scope']='Operation events include current-stream waits, exclude reference checks/head/loss/optimizer/P2P. Attempt0 includes cold JIT; attempt1 reuses all compiled kernels. No MFU claim.'
        return report


def run(plan,output):
    namespace={**vars(parent),'_stage':SimpleNamespace(Stage=TimedStage),'__doc__':__doc__}
    exec(compile(source(),__file__+':native_stage_probe','exec'),namespace)
    return namespace['run'](plan,output)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(parent.base.read(args.plan),args.output)
