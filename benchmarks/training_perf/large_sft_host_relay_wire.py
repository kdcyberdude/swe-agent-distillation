"""Pinned-host byte relay for the unchanged six-stage packet program.

Gloo receives CPU bytes only. Separate send/receive workers bridge CUDA events
and two copy streams; the main stream joins each receive at its consumer.
Pinned input reuse waits for the previous H2D read, GPU input reuse follows its
old consumer, and output reuse waits for its completed D2H/send. This is an
unqualified prototype until actual packet, memory and cost checks pass.
"""
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from threading import Lock
from types import SimpleNamespace

try:
    from . import large_sft_overlap_wire_runtime as parent
    from . import large_sft_overlap_wire_schedule as compiler
except ImportError:
    import large_sft_overlap_wire_runtime as parent
    import large_sft_overlap_wire_schedule as compiler

POLICY='pinned_CPU_Gloo_bytes_with_D2H_and_H2D_copy_streams'


class Request:
    def __init__(self,runtime,future,receive):
        self.runtime,self.future,self.receive=runtime,future,receive

    def is_completed(self):return self.future.done()

    def wait(self):
        event=self.future.result()
        if self.receive:self.runtime.torch.cuda.current_stream(self.runtime.device).wait_event(event)


class Runtime(parent.Runtime):
    def __init__(self,torch,dist,compiled,stage):
        assert compiler.drain(compiled)['complete'],'Blocking wire proof required'
        super().__init__(torch,dist,compiled,stage)
        assert dist.get_backend()=='nccl','Original default NCCL world must remain'
        self.real_dist=dist;self.rank=compiled['gpus'][stage]
        self.group=dist.new_group(ranks=list(range(6)),backend='gloo',timeout=timedelta(seconds=90))
        assert dist.get_backend(self.group)=='gloo' and dist.get_backend()=='nccl'
        self.lock=Lock()
        self.send_stream=torch.cuda.Stream(device=self.device);self.recv_stream=torch.cuda.Stream(device=self.device)
        self.host_inputs=[torch.empty(v.shape,dtype=torch.bfloat16,pin_memory=True) for v in self.input_buffers]
        self.host_outputs=[torch.empty(v.shape,dtype=torch.bfloat16,pin_memory=True) for v in self.output_buffers]
        assert all(v.is_pinned() and v.device.type=='cpu' for v in self.host_inputs+self.host_outputs)
        self.input_done=[None]*len(self.host_inputs);self.output_requests=[None]*len(self.host_outputs)
        self.recv_rows=[r for r in self.program if r['kind']=='recv'];self.send_rows=[r for r in self.program if r['kind']=='send']
        self.dist=SimpleNamespace(irecv=self.irecv,isend=self.isend)
        self.send_pool=self.recv_pool=None

    def event(self):
        event=self.torch.cuda.Event();event.record(self.torch.cuda.current_stream(self.device));return event

    def tag(self,row):
        tag=self.passes*len(self.compiled['messages'])+row['message']
        assert 0<=tag<2**31
        return tag

    def irecv(self,value,src):
        row=self.recv_rows[self.receives%len(self.recv_rows)];slot=row['slot']
        assert row['peer']==src and value.data_ptr()==self.input_buffers[slot].data_ptr()
        previous=self.input_done[slot];consumer=self.event();tag=self.tag(row)
        host=self.host_inputs[slot][:,:row['end']-row['start']]
        def receive():
            if previous is not None:previous.synchronize()
            with self.lock:request=self.real_dist.irecv(host.view(self.torch.uint8),src=src,group=self.group,tag=tag)
            assert request.wait()
            with self.torch.cuda.stream(self.recv_stream):
                self.recv_stream.wait_event(consumer);value.copy_(host,non_blocking=True)
                done=self.event()
            self.input_done[slot]=done
            return done
        return Request(self,self.recv_pool.submit(receive),True)

    def isend(self,value,dst):
        row=self.send_rows[self.sends%len(self.send_rows)];slot=row['slot']
        assert row['peer']==dst and value.data_ptr()==self.output_buffers[slot].data_ptr()
        previous=self.output_requests[slot];assert previous is None or previous.done(),'Pinned output still leased'
        produced=self.event();tag=self.tag(row);host=self.host_outputs[slot][:,:row['end']-row['start']]
        def send():
            with self.torch.cuda.stream(self.send_stream):
                self.send_stream.wait_event(produced);host.copy_(value,non_blocking=True)
                done=self.event()
            done.synchronize()
            with self.lock:request=self.real_dist.isend(host.view(self.torch.uint8),dst=dst,group=self.group,tag=tag)
            assert request.wait()
            return done
        future=self.send_pool.submit(send);self.output_requests[slot]=future
        return Request(self,future,False)

    def execute(self,compute):
        assert self.send_pool is self.recv_pool is None
        # Two serial workers suffice because the stronger blocking program
        # drains. Do not hold the Gloo submission lock during request.wait().
        initialize=lambda:self.torch.cuda.set_device(self.rank)
        with ThreadPoolExecutor(max_workers=1,initializer=initialize) as sends,ThreadPoolExecutor(max_workers=1,initializer=initialize) as receives:
            self.send_pool,self.recv_pool=sends,receives
            try:result=super().execute(compute)
            finally:self.send_pool=self.recv_pool=None
        assert all(f is None or f.done() for f in self.output_requests)
        return {**result,'host_relay':dict(policy=POLICY,progress_workers_closed=True,
            pinned_host_bytes=sum(v.numel()*v.element_size() for v in self.host_inputs+self.host_outputs),
            only_CPU_byte_tensors_submitted_to_Gloo=True,original_default_NCCL_world_preserved=True)}
