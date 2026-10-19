"""Two-buffer decode/VJP operation canary, not a model owner binding.

Use the qualified decoder unchanged except for its output allocation. The
producer waits for a slot's last reader; the consumer waits for its decode.
No pending launch allocates another weight or changes a matrix contraction.
"""
import inspect

try:
    from . import large_sft_marlin_weight_decode_v3 as decoder
except ImportError:
    import large_sft_marlin_weight_decode_v3 as decoder


def source():
    original=inspect.getsource(decoder.decode)
    before='def decode(packed,scales,indices,*,n,k,group_n,offset=0):'
    after='def decode(packed,scales,indices,*,n,k,group_n,offset=0,output):'
    allocation='    weight=torch.empty((n,k),dtype=torch.bfloat16,device=packed.device)'
    external=('    assert output.dtype==torch.bfloat16 and output.device==packed.device\n'
        '    assert output.shape==(n,k) and output.is_contiguous()\n    weight=output')
    assert original.count(before)==original.count(allocation)==1
    changed=original.replace(before,after,1).replace(allocation,external,1)
    assert changed.replace(external,allocation,1).replace(after,before,1)==original
    return changed


_scope={**vars(decoder)}
exec(compile(source(),__file__+':same_decoder_into_reusable_output','exec'),_scope)
decode_into=_scope['decode']


class Ring:
    def __init__(self,torch,buffers,decode,matmul):
        assert len(buffers)==2 and buffers[0].numel()==buffers[1].numel()
        assert buffers[0].data_ptr()!=buffers[1].data_ptr()
        self.torch,self.buffers,self.decode,self.matmul=torch,buffers,decode,matmul
        self.compute=torch.cuda.current_stream();self.producer=torch.cuda.Stream()
        self.ready=[torch.cuda.Event() for _ in buffers]
        self.done=[torch.cuda.Event() for _ in buffers];self.used=[False,False]

    def run(self,items,*,overlap,keep=False):
        assert items and self.torch.cuda.current_stream()==self.compute
        # Include first decode and all prior work in every measured sequence.
        self.producer.wait_stream(self.compute)
        outputs=[];current=None
        def produce(index):
            slot=index%2;item=items[index];n,k=item['shape']
            assert n*k<=self.buffers[slot].numel()
            weight=self.buffers[slot][:n*k].view(n,k)
            target=self.producer if overlap else self.compute
            with self.torch.cuda.stream(target):
                if self.used[slot]:target.wait_event(self.done[slot])
                self.decode(item,weight);self.ready[slot].record()
            return weight
        if overlap:current=produce(0)
        for index,item in enumerate(items):
            slot=index%2
            if not overlap:current=produce(index)
            self.compute.wait_event(self.ready[slot])
            upcoming=produce(index+1) if overlap and index+1<len(items) else None
            value=self.matmul(item,current);self.done[slot].record();self.used[slot]=True
            if keep:outputs.append(value)
            current=upcoming
        return outputs if keep else value

    def close(self):
        self.producer.synchronize();self.compute.synchronize()
        assert all(event.query() for event,used in zip(self.done,self.used) if used)
