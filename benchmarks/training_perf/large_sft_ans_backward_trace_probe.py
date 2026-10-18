"""One warm backward packet CUDA timeline in the unchanged guarded stage.

The input-reuse screen showed no speed gain. This diagnostic measures device
kernels, copies and gaps in the retained faster encoder; it cannot promote
stage timing, useful SFT MFU or quality.
"""
from contextlib import contextmanager
import hashlib
from pathlib import Path

try:
    from . import large_sft_ans_quota_margin_stage_perf as parent
except ImportError:
    import large_sft_ans_quota_margin_stage_perf as parent

TRACE=None
base_profile=parent.main.__globals__['_packet_profile']
base_profiles=parent.main.__globals__['_profiles']


class Capture:
    def __init__(self,path):self.path=path;self.proof=None

    def run(self,torch,memory,original,stage,*args,**kwargs):
        key=(memory.ACTIVE.execution.repetition,stage.layers[0].values.document,args[0])
        if key!=(1,2,16384):return original(stage,*args,**kwargs)
        assert self.proof is None and not self.path.exists()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],
                record_shapes=False,profile_memory=False,with_stack=False) as capture:
            with torch.profiler.record_function('stage3_warm_doc2_middle_backward'):
                result=original(stage,*args,**kwargs)
        capture.export_chrome_trace(str(self.path));assert self.path.stat().st_size<16*2**20
        with self.path.open('rb') as file:digest=hashlib.file_digest(file,'sha256').hexdigest()
        self.proof=dict(path=str(self.path),sha256=digest,bytes=self.path.stat().st_size,
            repetition=1,document=2,start=16384,physical_gpu=3,excluded_from_timing=True)
        return result


@contextmanager
def packet_profile(torch,stage_class,memory):
    assert TRACE is not None
    with base_profile(torch,stage_class,memory) as samples:
        original=stage_class.backward
        def backward(stage,*args,**kwargs):return TRACE.run(torch,memory,original,stage,*args,**kwargs)
        stage_class.backward=backward
        try:yield samples
        finally:
            assert stage_class.backward is backward
            stage_class.backward=original


def profiles(samples):
    assert TRACE.proof is not None
    return {**base_profiles(samples),'diagnostic_CUDA_trace_precludes_performance_claim':True,
        'warm_backward_CUDA_trace':TRACE.proof}


def validate_settings(plan):
    global TRACE
    parent.validate_settings(plan)
    assert plan['ANS_one_warm_backward_CUDA_trace'] is True
    path=Path(plan['ANS_warm_backward_trace_path'])
    assert path==Path(plan['queue_directory'])/'worker/warm_middle_backward.cuda_trace.json'
    assert TRACE is None and not path.exists()
    TRACE=Capture(path)
    return plan


scope={**parent.main.__globals__,'__file__':__file__,'__doc__':__doc__,
    'validate_settings':validate_settings,'_packet_profile':packet_profile,'_profiles':profiles}
exec(compile(parent.source(),__file__+':unchanged_guarded_stage_one_packet_trace','exec'),scope)
main=scope['main']


if __name__=='__main__':main()
