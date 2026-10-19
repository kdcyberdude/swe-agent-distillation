"""Bounded CPU-Gloo helper RPC for the current one-KV backward frame.

Owner4 submits fresh, contiguous BF16 tensors to independent workers. Helpers1/5
progress on private streams; EOF joins them before the original world collective.
This operation prototype does not patch or admit the training worker.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import timedelta
from threading import BoundedSemaphore, Lock, Thread

try:
    from . import large_sft_recomputed_KV_frame as frame
except ImportError:
    import large_sft_recomputed_KV_frame as frame

OWNER=4
HEADS={1:0,5:1}
PRELOAD,BACKWARD,EOF,ECHO=range(4)


def shapes(header,reply=False):
    version,op,sequence,epoch,doc,index,head,total,start,end=header
    assert version==1 and op in (PRELOAD,BACKWARD,EOF,ECHO)
    assert min(sequence,epoch)>=0 and 0<=doc<6 and index in (41,47) and head in (0,1)
    assert 12288<=total<=32768
    if op==EOF:
        assert start==end==0
        return ()
    assert start%1024==0 and 0<=start<end<=total and end==min(start+1024,total)
    n=end-start;q=(1,8,n,512);kv=(1,1,n,512);incoming=(1,n,8,512)
    if op==PRELOAD:return () if reply else (kv,kv)
    if op==BACKWARD:return (q,kv,kv) if reply else (q,incoming)
    return (q,kv,kv,incoming)


def byte_count(layout):
    from math import prod
    return 2*sum(prod(shape) for shape in layout)


class Ledger:
    def __init__(self,rank):
        assert rank in HEADS
        self.rank=rank;self.sequence=0;self.epoch=0;self.live={};self.retired=set();self.closed=False
        self.maximum_frames=0;self.preloads=self.backwards=self.echoes=0

    def accept(self,header):
        assert not self.closed
        shapes(header);_,op,sequence,epoch,doc,index,head,total,start,end=header
        assert head==HEADS[self.rank] and sequence==self.sequence and epoch>=self.epoch
        key=(epoch,doc,index,head)
        if op==EOF:
            assert not self.live,'EOF before helper frames drain'
            self.closed=True
        elif op==ECHO:
            assert not self.live
            self.echoes+=1
        elif op==PRELOAD:
            assert key not in self.retired,'Retired frame replay'
            if key not in self.live:
                assert start==0 and len(self.live)<4,'Bounded raw KV frame count'
                self.live[key]=dict(total=total,forward=0,backward=None)
            row=self.live[key]
            assert row['total']==total and row['backward'] is None and row['forward']==start
            row['forward']=end;self.preloads+=1
        else:
            row=self.live[key]
            assert row['total']==total and row['forward']==total
            if row['backward'] is None:row['backward']=total
            assert row['backward']==end,'Reverse packet order or duplicate backward'
            row['backward']=start;self.backwards+=1
            if start==0:self.retired.add(key);del self.live[key]
        self.maximum_frames=max(self.maximum_frames,len(self.live));self.sequence+=1;self.epoch=epoch
        return key


def views(torch,storage,layout):
    output=[];offset=0
    for shape in layout:
        size=byte_count((shape,));output.append(storage[offset:offset+size].view(torch.bfloat16).view(shape));offset+=size
    assert storage.numel()==offset
    return tuple(output)


def to_host(torch,values,stream,ready=None):
    if not values:return None,None
    assert all(v.device.index==stream.device.index and v.dtype==torch.bfloat16 and v.is_contiguous() for v in values)
    with torch.cuda.stream(stream):
        if ready is not None:stream.wait_event(ready)
        packed=torch.cat([value.view(torch.uint8).reshape(-1) for value in values])
        host=torch.empty(packed.numel(),dtype=torch.uint8,pin_memory=True)
        host.copy_(packed,non_blocking=True);done=torch.cuda.Event();done.record(stream)
        # The worker waits on this event before its temporary packed tensor dies.
        done.synchronize()
    return host,done


class Request:
    def __init__(self,client,future):self.client=client;self.future=future;self.released=False

    @contextmanager
    def consume(self):
        assert not self.released
        result,event=self.future.result()
        if event is not None:
            stream=self.client.torch.cuda.current_stream(self.client.device);stream.wait_event(event)
            for value in result:value.record_stream(stream)
        try:yield result
        finally:
            self.future=None;self.released=True;self.client.slots.release()
            self.client.pending.remove(self)


class Client:
    def __init__(self,torch,dist,group,helper,allocation_lock):
        assert helper in HEADS and dist.get_rank()==OWNER
        self.torch,self.dist,self.group,self.helper=torch,dist,group,helper
        self.device=torch.device('cuda',OWNER);self.stream=torch.cuda.Stream(device=self.device)
        self.lock=allocation_lock;self.slots=BoundedSemaphore(2);self.pending=set();self.sequence=0;self.closed=False
        self.pool=ThreadPoolExecutor(max_workers=1,initializer=lambda:torch.cuda.set_device(OWNER))
        self.sent_bytes=self.received_bytes=0

    def submit(self,op,*,epoch,doc,index,total,start=0,end=0,values=()):
        assert not self.closed and self.slots.acquire(blocking=False),'Consume prior requests before the two-slot bound'
        header=(1,op,self.sequence,epoch,doc,index,HEADS[self.helper],total,start,end)
        layout=shapes(header)
        assert tuple(tuple(v.shape) for v in values)==layout
        ready=self.torch.cuda.Event();ready.record(self.torch.cuda.current_stream(self.device))
        self.sequence+=1
        def exchange():
            torch=self.torch;dist=self.dist
            with self.lock:host,_=to_host(torch,values,self.stream,ready)
            dist.send(torch.tensor(header,dtype=torch.int64,device='cpu'),dst=self.helper,group=self.group)
            if host is not None:dist.send(host,dst=self.helper,group=self.group);self.sent_bytes+=host.numel()
            response=torch.empty(10,dtype=torch.int64,device='cpu');dist.recv(response,src=self.helper,group=self.group)
            assert tuple(response.tolist())==header,'Wrong request identity in helper response'
            layout=shapes(header,True);size=byte_count(layout)
            if not size:return (),None
            received=torch.empty(size,dtype=torch.uint8,pin_memory=True)
            dist.recv(received,src=self.helper,group=self.group);self.received_bytes+=size
            with self.lock,self.torch.cuda.stream(self.stream):
                storage=torch.empty(size,dtype=torch.uint8,device=self.device)
                storage.copy_(received,non_blocking=True);event=torch.cuda.Event();event.record(self.stream)
                # Keep the pinned source alive until its private H2D completes.
                event.synchronize()
                return views(torch,storage,layout),event
        request=Request(self,self.pool.submit(exchange));self.pending.add(request)
        if op==EOF:self.closed=True
        return request

    def finish(self):
        assert self.closed and not self.pending,'Consume EOF and all replies before the world collective'
        self.pool.shutdown(wait=True);self.stream.synchronize()
        return dict(helper=self.helper,requests=self.sequence,sent_bytes=self.sent_bytes,received_bytes=self.received_bytes,
            progress_worker_closed=True,two_outstanding_request_bound=2)


class Server:
    def __init__(self,torch,dist,group,rank,allocation_lock):
        assert rank in HEADS and dist.get_rank()==rank
        self.torch,self.dist,self.group,self.rank=torch,dist,group,rank
        self.device=torch.device('cuda',rank);self.lock=allocation_lock
        self.stream=torch.cuda.Stream(device=self.device,priority=-1)
        self.ledger=Ledger(rank);self.frames={};self.reports=[];self.error=None;self.costs={}
        self.thread=Thread(target=self.run,name='single-KV-helper',daemon=True)

    def start(self):self.thread.start()

    def run(self):
        torch=self.torch;torch.cuda.set_device(self.rank)
        try:
            while not self.ledger.closed:
                header_tensor=torch.empty(10,dtype=torch.int64,device='cpu')
                self.dist.recv(header_tensor,src=OWNER,group=self.group)
                header=tuple(header_tensor.tolist());key=self.ledger.accept(header)
                layout=shapes(header);size=byte_count(layout);host=None
                if size:
                    host=torch.empty(size,dtype=torch.uint8,pin_memory=True)
                    self.dist.recv(host,src=OWNER,group=self.group)
                with self.lock,torch.cuda.stream(self.stream):
                    if size:
                        storage=torch.empty(size,dtype=torch.uint8,device=self.device);storage.copy_(host,non_blocking=True)
                        values=views(torch,storage,layout)
                    else:values=()
                    _,op,_,_,_,index,_,total,start,_=header
                    if op==PRELOAD:
                        if key not in self.frames:
                            self.frames[key]=frame.Frame(torch,total,self.device,index=index);self.costs[key]=0.0
                        self.frames[key].preload(*values,start);result=()
                    elif op==BACKWARD:
                        current=self.frames[key]
                        began=torch.cuda.Event(enable_timing=True);ended=torch.cuda.Event(enable_timing=True)
                        began.record(self.stream)
                        if current.backward_cursor is None:current.begin_backward()
                        result=current.backward(*values,start)
                        ended.record(self.stream)
                        if start==0:
                            closing=current.finish();del self.frames[key]
                    elif op==ECHO:result=values
                    else:
                        assert not self.frames
                        result=()
                    outgoing,_=to_host(torch,result,self.stream)
                    # Also close preload/EOF work before acknowledging its identity.
                    done=torch.cuda.Event();done.record(self.stream);done.synchronize()
                    if op==BACKWARD:
                        self.costs[key]+=began.elapsed_time(ended)/1000
                        if start==0:
                            self.reports.append(dict(key=key,backward_CUDA_seconds=self.costs.pop(key),**closing))
                    result=values=storage=host=None
                self.dist.send(header_tensor,dst=OWNER,group=self.group)
                if outgoing is not None:self.dist.send(outgoing,dst=OWNER,group=self.group)
            self.stream.synchronize()
        except BaseException as error:self.error=error

    def finish(self):
        self.thread.join(timeout=180)
        assert not self.thread.is_alive(),'Helper did not drain before the world collective'
        if self.error is not None:raise self.error
        assert self.ledger.closed and not self.frames
        return dict(helper=self.rank,preload_packets=self.ledger.preloads,backward_packets=self.ledger.backwards,
            echoes=self.ledger.echoes,maximum_raw_frames=self.ledger.maximum_frames,frames=self.reports,
            progress_worker_closed=True,private_stream_drained_before_world_collective=True)


def groups(dist):
    return {helper:dist.new_group(ranks=sorted((OWNER,helper)),backend='gloo',timeout=timedelta(seconds=180)) for helper in HEADS}


def allocation_lock():return Lock()
