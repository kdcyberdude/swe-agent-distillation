"""Observe CPU request waits without changing the qualified host byte relay."""
import time
from types import FunctionType

try:
    from . import large_sft_host_relay_wire as parent
except ImportError:
    import large_sft_host_relay_wire as parent


class Request(parent.Request):
    def __init__(self,runtime,future,receive):
        super().__init__(runtime,future,receive)
        rows=runtime.recv_rows if receive else runtime.send_rows
        count=runtime.receives if receive else runtime.sends
        row=rows[count%len(rows)];wire=runtime.compiled['messages'][row['message']]
        self.sample=dict(repetition=runtime.passes,receive=receive,message=row['message'],peer=row['peer'],
            phase=wire['phase'],document=wire['document'],start=row['start'],end=row['end'])

    def wait(self):
        before=time.monotonic();result=super().wait();after=time.monotonic()
        self.runtime.wait_samples.append(dict(self.sample,CPU_start_monotonic_seconds=before,CPU_stop_monotonic_seconds=after))
        return result


class Runtime(parent.Runtime):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self.wait_samples=[]

    irecv=FunctionType(parent.Runtime.irecv.__code__,{**parent.Runtime.irecv.__globals__,'Request':Request},'irecv')
    isend=FunctionType(parent.Runtime.isend.__code__,{**parent.Runtime.isend.__globals__,'Request':Request},'isend')


def runtime(torch,dist,compiled,stage):
    return (Runtime if compiled['gpus'][stage]==4 else parent.Runtime)(torch,dist,compiled,stage)
