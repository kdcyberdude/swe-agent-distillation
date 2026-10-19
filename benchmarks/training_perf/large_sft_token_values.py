"""Fixed raw BF16 token records for exact root/O/MLP replay values.

Records use contiguous field ranges, including a natural short final block.
One asynchronous host copy per layer/block has no device-size .item() or codec.
Selected layers keep gate/up/down records on device; roots/O remain on host.
All copy dependencies and both traversal directions are explicitly tracked.
"""
try:
    from .large_sft_global_token_stream import Cursor
except ImportError:
    from large_sft_global_token_stream import Cursor

ROOT=(('root',5376),('O',5376))
MLP=(('gate',21504),('up',21504),('down',5376))
FIELDS=ROOT+MLP


def pack(torch,values,fields,tokens):
    tensors=[values[name] for name,_ in fields]
    for tensor,(_,width) in zip(tensors,fields):
        assert tuple(tensor.shape)==(1,tokens,width) and tensor.dtype==torch.bfloat16
    return torch.cat([value.reshape(-1) for value in tensors])


def unpack(record,fields,tokens):
    assert record.ndim==1 and record.numel()==sum(width for _,width in fields)*tokens
    result={};offset=0
    for name,width in fields:
        result[name]=record[offset:offset+width*tokens].view(1,tokens,width)
        offset+=width*tokens
    return result


class Cache:
    def __init__(self,torch,device,stream,*,GPU_MLP=False,capacity=32212):
        assert device.type=='cuda' and capacity==32212
        self.torch,self.device,self.stream=torch,device,stream
        self.host_fields=ROOT if GPU_MLP else FIELDS
        self.host_width=sum(width for _,width in self.host_fields)
        self.host=torch.empty(capacity*self.host_width,dtype=torch.bfloat16,pin_memory=True)
        self.gpu=(torch.empty(capacity*sum(width for _,width in MLP),device=device,dtype=torch.bfloat16)
            if GPU_MLP else None)
        self.capacity=capacity;self.pending=None;self.forward_cursor=self.backward_cursor=None
        self.events=[];self.puts=self.prefetches=self.takes=0;self.closed=True

    def begin(self,total):
        assert self.closed and self.pending is None and 0<total<=self.capacity
        self.total=total;self.forward_cursor=Cursor(total);self.backward_cursor=Cursor(total,True)
        self.events=[];self.puts=self.prefetches=self.takes=0;self.closed=False

    def put(self,start,values):
        end=start+values['root'].shape[1]
        assert start%1024==0 and end==min(start+1024,self.total)
        self.forward_cursor.begin(start,end)
        try:
            payload=pack(self.torch,values,self.host_fields,end-start)
            if self.gpu is not None:
                width=sum(width for _,width in MLP)
                self.gpu[start*width:end*width].copy_(pack(self.torch,values,MLP,end-start))
            ready=self.torch.cuda.Event();ready.record(self.torch.cuda.current_stream(self.device))
            self.events.append(ready)
            with self.torch.cuda.stream(self.stream):
                self.stream.wait_event(ready)
                self.host[start*self.host_width:end*self.host_width].copy_(payload,non_blocking=True)
            payload.record_stream(self.stream)
            self.puts+=1;self.forward_cursor.complete()
        except BaseException:
            self.forward_cursor.failed=True
            raise

    def prefetch(self,start):
        self.forward_cursor.finish()
        assert not self.closed and self.pending is None
        end=min(start+1024,self.total)
        self.backward_cursor.begin(start,end)
        try:
            # The same copy stream orders this H2D after every earlier D2H.
            with self.torch.cuda.stream(self.stream):
                payload=self.host[start*self.host_width:end*self.host_width].to(self.device,non_blocking=True)
                ready=self.torch.cuda.Event();ready.record(self.stream)
            self.events.append(ready);self.pending=(start,end,payload,ready)
            self.prefetches+=1
        except BaseException:
            self.backward_cursor.failed=True
            raise

    def take(self,start):
        assert self.pending is not None and self.pending[0]==start
        _,end,payload,ready=self.pending
        current=self.torch.cuda.current_stream(self.device);current.wait_event(ready)
        payload.record_stream(current)
        values=unpack(payload,self.host_fields,end-start)
        if self.gpu is not None:
            width=sum(width for _,width in MLP)
            values.update(unpack(self.gpu[start*width:end*width],MLP,end-start))
        self.pending=None;self.takes+=1;self.backward_cursor.complete()
        return values

    def finish(self):
        assert not self.closed and self.pending is None
        self.forward_cursor.finish();self.backward_cursor.finish()
        assert self.puts==self.prefetches==self.takes==(self.total+1023)//1024
        self.stream.synchronize()
        assert all(event.query() for event in self.events)
        self.closed=True

    def report(self):
        return dict(total_tokens=self.total,capacity_tokens=self.capacity,puts=self.puts,
            prefetches=self.prefetches,takes=self.takes,closed=self.closed,
            host_capacity_bytes=self.host.numel()*2,host_useful_bytes=self.total*self.host_width*2,
            GPU_MLP_capacity_bytes=0 if self.gpu is None else self.gpu.numel()*2,
            raw_BF16=True,copy_events=len(self.events))
