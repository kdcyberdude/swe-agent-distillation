"""One middle-record CUDA API trace inside the unchanged exact-record proof."""
import hashlib
import json
from pathlib import Path
import time
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_ans_encode_profile as profile
    from . import large_sft_ans_encode_profile_probe as parent
except ImportError:
    import large_sft_ans_encode_profile as profile
    import large_sft_ans_encode_profile_probe as parent

PHASES=('initialize_pack_config','encode_submit','batch_index','logical_views','compact_and_hold')


class PhaseClock:
    def __init__(self,torch):
        self.torch=torch;self.calls=0;self.active=None

    def close(self):
        if self.active is not None:
            self.active.__exit__(None,None,None);self.active=None

    def __call__(self):
        stamp=time.perf_counter();self.close()
        if self.calls<len(PHASES):
            self.active=self.torch.profiler.record_function('ANS_'+PHASES[self.calls])
            self.active.__enter__()
        self.calls+=1
        return stamp


class Backend(profile.Backend):
    def __init__(self,plan):
        super().__init__(plan)
        self.API_trace=None

    def encode(self,torch,value):
        if self.encoded!=2 or self.device!=3:return super().encode(torch,value)
        assert self.API_trace is None
        clock=PhaseClock(torch)
        encode=FunctionType(profile.Backend.encode.__code__,{**profile.Backend.encode.__globals__,'_clock':clock},
            'encode',profile.Backend.encode.__defaults__,profile.Backend.encode.__closure__)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],
                record_shapes=False,profile_memory=False,with_stack=False) as capture:
            with torch.profiler.record_function('ANS_middle_record_encode'):
                try:result=encode(self,torch,value)
                finally:clock.close()
        assert clock.calls==len(PHASES)+1
        path=Path(self.plan['ANS_API_trace_output'])/'middle_record_encode.cuda_trace.json'
        assert not path.exists()
        capture.export_chrome_trace(str(path));assert path.stat().st_size<8*2**20
        with path.open('rb') as file:digest=hashlib.file_digest(file,'sha256').hexdigest()
        self.API_trace=dict(path=str(path),sha256=digest,bytes=path.stat().st_size,physical_gpu=3,
            record=3,excluded_from_timing=True,scope='Single diagnostic encode only; profiler entry/exit changes synchronization.')
        return result

    def close(self):
        return {**super().close(),'encoder_API_trace':self.API_trace}


fields=SimpleNamespace(**{**vars(parent.fields),'Backend':Backend})
operation=FunctionType(parent.run.__code__,{**parent.run.__globals__,'fields':fields,
    '__file__':__file__,'__doc__':__doc__},'run')


def validate(plan):
    parent.validate(plan)
    assert plan['ANS_encode_CUDA_API_trace'] is True
    return plan


def run(plan,output):
    assert output.resolve()==Path(plan['ANS_API_trace_output']).resolve()
    operation(plan,output)
    result=json.loads((output/'result.json').read_text())
    traces=[row['proof']['encoder_API_trace'] for row in result['backends'] if row['proof']['encoder_API_trace'] is not None]
    assert len(traces)==1 and traces[0]['physical_gpu']==3 and traces[0]['record']==3
    result['encoder_API_trace']=traces[0]
    (output/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


main=FunctionType(parent.main.__code__,{**parent.main.__globals__,'validate':validate,'run':run,
    '__file__':__file__,'__doc__':__doc__},'main')


if __name__=='__main__':main()
