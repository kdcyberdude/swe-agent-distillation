"""Calibrate complete native token-range attention after original byte gates.

Measure the existing operation probe's actual frame calls with CUDA events.
Keep every retained-input/output/statistics/gradient gate. Timing excludes
reference/validation copies outside frame calls, source loading and model
communication. No model, pipeline throughput or MFU admission.
"""
import argparse
from pathlib import Path
import time
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_run as base
    from . import large_sft_global_token_stream_probe as global_probe
    from . import large_sft_local_token_stream_probe as local_probe
except ImportError:
    import large_sft_run as base
    import large_sft_global_token_stream_probe as global_probe
    import large_sft_local_token_stream_probe as local_probe


def run(plan,output):
    parent={'global':global_probe,'local':local_probe}[plan['kind']]
    original=parent.stream.Frame;events=[]
    class Frame(original):
        def measured(self,phase,operation,*args):
            torch=self.torch
            start,stop=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            host=time.monotonic();start.record()
            result=operation(*args);stop.record()
            events.append((phase,args[-1],start,stop,time.monotonic()-host))
            return result
        def forward(self,*args):return self.measured('forward',super().forward,*args)
        def backward(self,*args):return self.measured('backward',super().backward,*args)
    stream=SimpleNamespace(**{**vars(parent.stream),'Frame':Frame})
    operation=getattr(parent,'operations' if plan['kind']=='global' else 'operation')
    replacement=FunctionType(operation.__code__,{**vars(parent),'stream':stream},operation.__name__)
    runner=FunctionType(parent.run.__code__,{**vars(parent),operation.__name__:replacement},'run')
    runner(plan,output)
    result=base.read(output/'result.json');assert result['complete'] and result['passed']
    rows=[]
    for phase,start,first,last,host in events:
        last.synchronize()
        rows.append(dict(phase=phase,start=start,GPU_stream_seconds=first.elapsed_time(last)/1000,
            host_dispatch_seconds=host))
    assert len(rows)==96 and sum(r['phase']=='forward' for r in rows)==32
    backward=[r for r in rows if r['phase']=='backward']
    report=dict(schema='large_sft_token_attention_profile_v1',kind=plan['kind'],physical_gpu=plan['physical_gpu'],
        scope=__doc__,source_sha256=plan['source_sha256'],rows=rows,
        native_byte_result=dict(path=str(output/'result.json'),sha256=base.sha(output/'result.json')),
        full_sequence_forward_stream_seconds=sum(r['GPU_stream_seconds'] for r in rows if r['phase']=='forward'),
        full_sequence_actual_VJP_stream_seconds=sum(r['GPU_stream_seconds'] for r in backward[:32]),
        full_sequence_dense_VJP_stream_seconds=sum(r['GPU_stream_seconds'] for r in backward[32:]),
        admitted=False,MFU_qualified=False,training_quality_qualified=False)
    base.write(output/'token_attention_timing.json',report)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(base.read(args.plan),args.output)
