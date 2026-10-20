"""Bounded event-gated CPU hashing and owned-gradient persistence.

Parameter copies stay on the caller's current CUDA stream, before/after Adam
at the original snapshot points. A single background worker reads pinned CPU
bytes only after the final copy event completes. Both slots apply backpressure;
closure requires every original SHA/change check and gradient file to finish.
This helper has no model admission or performance qualification.
"""
import hashlib
import json
from pathlib import Path
from queue import Empty,Full,Queue
from threading import Thread,get_ident
import time


def byte_sha(value):
    return hashlib.sha256(memoryview(value.numpy())).hexdigest()


def save_owned(value,shape,path,entries,torch):
    from safetensors.torch import save_file
    path=Path(path);assert not path.exists()
    save_file(dict(owned_document_gradients=value.view(torch.bfloat16).reshape(shape)),str(path),
        metadata=dict(entries=json.dumps(entries,sort_keys=True),scope='BF16 owned per-document sums before original native AVG'))
    with path.open('rb') as file:return hashlib.file_digest(file,'sha256').hexdigest()


def parameter_metadata(parameters,torch,rank):
    assert len(parameters)==220
    assert all(p.dtype==torch.bfloat16 and p.ndim==2 and p.device.type=='cuda' and p.device.index==rank for p in parameters)
    return tuple((id(p),p.data_ptr(),tuple(p.shape),tuple(p.stride()),p.numel()*p.element_size()) for p in parameters)


class Diagnostics:
    def __init__(self,torch,rank,parameters,send):
        assert type(rank) is int and rank in range(6) and torch.cuda.current_device()==rank
        assert send.dtype==torch.bfloat16 and send.device.index==rank and send.is_contiguous()
        self.torch,self.rank,self.owner=torch,rank,get_ident()
        self.stream=torch.cuda.current_stream(torch.device('cuda',rank))
        self.metadata=parameter_metadata(parameters,torch,rank)
        self.parameter_bytes=sum(row[-1] for row in self.metadata)
        self.owned_shape=tuple(send.shape);self.owned_bytes=send.numel()*send.element_size()
        self.available=Queue(maxsize=2);self.pending=Queue(maxsize=2);self.completed=Queue()
        self.slots=[];self.records=[];self.active=None;self.submitted=0;self.error=None;self.closed=False
        for index in range(2):
            buffers={key:torch.empty(size,dtype=torch.uint8,device='cpu',pin_memory=True)
                for key,size in (('before',self.parameter_bytes),('after',self.parameter_bytes),('owned',self.owned_bytes))}
            assert all(value.is_pinned() and value.is_contiguous() for value in buffers.values())
            self.slots.append(dict(**buffers,state='FREE',generation=0));self.available.put(index)
        self.thread=Thread(target=self.work,name=f'large_sft_diagnostics_GPU{rank}',daemon=True)
        self.thread.start()

    def check_error(self):
        if self.error is not None:raise RuntimeError('Asynchronous training diagnostics failed') from self.error

    def main(self):
        self.check_error()
        assert not self.closed and get_ident()==self.owner
        assert self.torch.cuda.current_device()==self.rank
        assert self.torch.cuda.current_stream(self.torch.device('cuda',self.rank))==self.stream

    def copy_parameters(self,buffer,parameters):
        assert parameter_metadata(parameters,self.torch,self.rank)==self.metadata
        offset=0
        for parameter,metadata in zip(parameters,self.metadata,strict=True):
            size=metadata[-1]
            buffer[offset:offset+size].copy_(parameter.detach().contiguous().view(self.torch.uint8).reshape(-1),non_blocking=True)
            offset+=size
        assert offset==self.parameter_bytes

    def before(self,parameters,repetition):
        self.main();assert self.active is None and type(repetition) is int and repetition==self.submitted
        began=time.monotonic()
        while True:
            self.check_error();assert time.monotonic()-began<60,'Diagnostic slots did not become available'
            try:index=self.available.get(timeout=.1);break
            except Empty:continue
        slot=self.slots[index];assert slot['state']=='FREE';slot['generation']+=1;slot['state']='BEFORE'
        token=(index,slot['generation'],repetition);self.active=token
        self.copy_parameters(slot['before'],parameters)
        return token

    def after(self,token,parameters):
        self.main();assert token==self.active
        slot=self.slots[token[0]];assert slot['generation']==token[1] and slot['state']=='BEFORE'
        self.copy_parameters(slot['after'],parameters);slot['state']='AFTER'

    def put(self,item):
        began=time.monotonic()
        while True:
            self.check_error();assert time.monotonic()-began<60,'Diagnostic task queue did not progress'
            try:self.pending.put(item,timeout=.1);return
            except Full:continue

    def submit(self,token,send,path,entries):
        self.main();assert token==self.active
        slot=self.slots[token[0]];assert slot['generation']==token[1] and slot['state']=='AFTER'
        assert tuple(send.shape)==self.owned_shape and send.dtype==self.torch.bfloat16 and send.device.index==self.rank and send.is_contiguous()
        slot['owned'].copy_(send.detach().view(self.torch.uint8).reshape(-1),non_blocking=True)
        event=self.torch.cuda.Event();event.record(self.stream)
        recorded=time.monotonic();slot['state']='PENDING'
        self.put(dict(token=token,event=event,path=str(path),entries=entries,event_recorded_monotonic_seconds=recorded))
        self.active=None;self.submitted+=1
        return self.drain()

    def consume(self,task):
        assert get_ident()!=self.owner and self.torch.cuda.current_device()==self.rank
        began=time.monotonic()
        while not task['event'].query():
            assert time.monotonic()-began<60,'Diagnostic copy event did not complete'
            time.sleep(.001)
        ready=time.monotonic();index,generation,repetition=task['token'];slot=self.slots[index]
        assert slot['state']=='PENDING' and slot['generation']==generation
        before=byte_sha(slot['before']);after=byte_sha(slot['after']);hashed=time.monotonic()
        assert before!=after,'Adapter bytes did not change'
        digest=save_owned(slot['owned'],self.owned_shape,task['path'],task['entries'],self.torch)
        result=dict(repetition=repetition,adapter_byte_evidence=dict(repetition=repetition,before_sha256=before,after_sha256=after,
            parameters=220,actual_adapter_bytes_changed=True),
            owned_document_gradients=dict(repetition=repetition,path=task['path'],sha256=digest),
            event_recorded_monotonic_seconds=task['event_recorded_monotonic_seconds'],event_query_succeeded_monotonic_seconds=ready,
            hash_finished_monotonic_seconds=hashed,persistence_finished_monotonic_seconds=time.monotonic(),
            host_access_after_successful_event_query=True,background_owning_device_verified=True)
        self.completed.put(result)
        slot['state']='FREE';self.available.put(index)

    def work(self):
        try:
            self.torch.cuda.set_device(self.rank)
            while True:
                task=self.pending.get()
                if task is None:return
                self.consume(task)
        except BaseException as error:self.error=error

    def drain(self):
        self.check_error();assert get_ident()==self.owner
        added=[]
        while True:
            try:result=self.completed.get_nowait()
            except Empty:break
            assert result['repetition']==len(self.records)
            self.records.append(result);added.append(result)
        return added

    def finish(self):
        self.main();assert self.active is None
        self.closed=True;self.put(None);self.thread.join(timeout=60);self.check_error()
        assert not self.thread.is_alive() and self.pending.empty() and self.available.qsize()==2
        assert all(slot['state']=='FREE' for slot in self.slots)
        self.drain();assert len(self.records)==self.submitted
        self.slots.clear()
        return dict(rank=self.rank,updates_including_reset_warmup=self.submitted,records=self.records,
            slots=2,requested_pinned_bytes=2*(2*self.parameter_bytes+self.owned_bytes),
            all_hash_change_checks_and_gradient_files_complete=True,all_buffers_returned=True,worker_thread_closed=True,
            parameter_copies_ordered_on_original_stream=True,host_reads_only_after_copy_event=True,
            actual_GPU_execution_verified=False,model_overhead_qualified=False,MFU_qualified=False)
