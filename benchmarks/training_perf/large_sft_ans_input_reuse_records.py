"""Exact direct records using one stable wire and cached input batches.

Refill the original integer planes on the checked compute stream. Output
encoding, size readback, compaction, decoder and native owner events stay the
same. Persistent scratch changes allocation lifetimes and needs fresh proofs.
"""
try:
    from . import large_sft_ans_gate_up_direct_records as parent
    from . import large_sft_ans_byte_planes as planes
except ImportError:
    import large_sft_ans_gate_up_direct_records as parent
    import large_sft_ans_byte_planes as planes

FIELD_BYTES=1024*21504*2
WIRE_BYTES=2*FIELD_BYTES
MAX_SHAPES=8


def pack_into(torch,value,output):
    assert value.is_cuda and value.dtype==torch.bfloat16 and value.is_contiguous()
    count=value.numel();assert count>0
    assert output.is_cuda and output.dtype==torch.uint8 and output.is_contiguous()
    assert output.device==value.device and output.numel()==2*count
    planes.kernels().pack_words[((count+1023)//1024,)](value.view(torch.int16),output,count,num_warps=4)


def source():
    original=parent.encode_source()
    before=('    wire = [planes.pack(torch, part) for part in parts[:2]]\n'
        '    arrays = [self.nvcomp.as_array(part, cuda_stream=self.stream) for part in wire]\n'
        '    source = self.nvcomp.as_arrays(arrays, cuda_stream=self.stream)')
    after='    wire, source = self.input(torch,parts[:2],tokens)\n    arrays = ()'
    assert original.count(before)==1
    changed=original.replace(before,after,1)
    assert changed.replace(after,before,1)==original
    return changed


scope=dict(parent.scope)
exec(compile(source(),__file__+':same_output_pipeline_reused_input_descriptors','exec'),scope)


class Backend(parent.Backend):
    encode=scope['encode']

    def __init__(self,plan):
        super().__init__(plan)
        self.wire=None
        self.inputs={}
        self.input_reuses=0

    def input(self,torch,parts,tokens):
        assert len(parts)==2 and all(p.numel()==tokens*21504 for p in parts)
        if self.wire is None:
            self.wire=torch.empty(WIRE_BYTES,device=parts[0].device,dtype=torch.uint8)
            assert self.wire.data_ptr()%256==0
        if tokens not in self.inputs:
            assert len(self.inputs)<MAX_SHAPES
            size=tokens*21504*2
            wire=[self.wire[:size],self.wire[FIELD_BYTES:FIELD_BYTES+size]]
            batch=self.nvcomp.as_arrays(self.wire,[0,FIELD_BYTES],[size,size],cuda_stream=self.stream)
            self.inputs[tokens]=wire,batch
        else:self.input_reuses+=1
        wire,batch=self.inputs[tokens]
        for part,output in zip(parts,wire):pack_into(torch,part,output)
        return wire,batch

    def close(self):
        assert not self.closed and self.codec is not None
        while self.pending:
            event,refs=self.pending.pop(0)
            event.synchronize();del refs
            self.retired_owners+=1
        shapes=sorted(self.inputs)
        self.inputs.clear()
        self.wire=None
        return {**super().close(),'input_batch_shapes':shapes,'input_batch_constructions':len(shapes),
            'input_batch_reuses':self.input_reuses,'input_wire_capacity_bytes':WIRE_BYTES,
            'input_batches_and_wire_released_before_codec_close':True}
