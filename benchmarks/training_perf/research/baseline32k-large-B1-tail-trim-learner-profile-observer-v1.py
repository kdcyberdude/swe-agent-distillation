"""Default-off CPU/CUDA learner profiler; never changes native call objects."""
from contextlib import contextmanager
import hashlib
import inspect
from pathlib import Path
import time

PROFILER_SHA='2e7e248cba6f46787aeb693cd3fb82a1328936dc37e41be86a8e490ea1051eb9'
TRACE_LIMIT=768*2**20


class NativeLearnerProfile:
    def __init__(self,torch,result,path):
        self.torch=torch;self.path=Path(path);self.profiler=None;self.active=False
        self.state=dict(attempted=False,stop_confirmed=False,backend_cleanup='not_started',trace_exported=False,
            trace_accepted=False,passed=False,errors=[],ranges=[],activities=['CPU','CUDA'],record_shapes=False,
            profile_memory=False,with_stack=False,with_flops=False,post_processing_timeout_s=10,
            trace_path=str(self.path),trace_acceptance_bytes=TRACE_LIMIT,profiler_source_sha256=PROFILER_SHA,
            scope='One native reconstructed B1 loss/backward diagnostic, including original gradient-statistics and synchronization. Cold learner compilation may be present. Profile timings are not controlled performance; no MFU/bandwidth/hardware-limit claim.')
        result['native_learner_profile']=self.state

    def error(self,phase,error,native_error=None):
        message=str(error)
        fatal=isinstance(error,(TimeoutError,MemoryError)) or type(error).__name__=='OutOfMemoryError' or any(x in message.lower() for x in
            ('cuda error:','cuda runtime error','cuda driver error','cuda_error_','cuda out of memory','device-side assert','illegal memory access'))
        self.state['errors'].append(dict(phase=phase,type=type(error).__name__,message=message[:2048],fatal=fatal,secondary_to_native_error=native_error is not None))
        if fatal and native_error is None:raise error

    def start(self):
        self.state['attempted']=True
        assert hashlib.sha256(Path(inspect.getfile(self.torch.profiler.profile)).read_bytes()).hexdigest()==PROFILER_SHA
        self.state['start_monotonic_ns']=time.monotonic_ns()
        try:
            self.profiler=self.torch.profiler.profile(activities=[self.torch.profiler.ProfilerActivity.CPU,self.torch.profiler.ProfilerActivity.CUDA],
                record_shapes=False,profile_memory=False,with_stack=False,with_flops=False,post_processing_timeout_s=10)
            self.profiler.start();self.active=True;self.state['backend_cleanup']='active'
        except Exception as error:
            self.error('start',error)
            self.finish()

    @contextmanager
    def phase(self,name):
        assert name in ('native_B1_forward_loss','native_B1_backward_and_original_sync')
        row=dict(name=name,start_monotonic_ns=time.monotonic_ns());self.state['ranges'].append(row)
        recorder=None;entered=False;native_error=None
        if self.active:
            try:
                recorder=self.torch.profiler.record_function(name);recorder.__enter__();entered=True
            except Exception as error:self.error('range_enter',error)
        try:yield
        except BaseException as error:
            native_error=error
            self.state['native_exception']=dict(type=type(error).__name__,message=str(error)[:2048])
            raise
        finally:
            row['end_monotonic_ns']=time.monotonic_ns()
            if entered:
                try:recorder.__exit__(type(native_error) if native_error else None,native_error,None)
                except Exception as error:self.error('range_exit',error,native_error)

    def finish(self,native_error=None):
        if self.state.get('finish_attempted'):return
        self.state['finish_attempted']=True;self.active=False
        if self.profiler is None:return
        try:
            self.profiler.stop();self.state.update(stop_confirmed=True,backend_cleanup='stop_confirmed')
        except Exception as error:
            self.state['backend_cleanup']='unknown_after_stop_error';self.error('stop',error,native_error)
        self.state['stop_monotonic_ns']=time.monotonic_ns()
        if not self.state['stop_confirmed']:return
        try:
            assert not self.path.exists(),'Append-only trace path already exists'
            self.profiler.export_chrome_trace(str(self.path));self.state['trace_exported']=True
            size=self.path.stat().st_size;self.state['trace_bytes']=size
            self.state['trace_accepted']=0<size<=TRACE_LIMIT
            if not self.state['trace_accepted']:self.error('acceptance',ValueError('Empty/oversize trace retained without truncation'),native_error)
        except Exception as error:self.error('export',error,native_error)
        self.state['passed']=self.state['trace_accepted'] and not self.state['errors']


if __name__=='__main__':
    print('{"default_off":true,"framework_GPU_Docker_calls":0}')
