"""Compare native repeatability and reused-input bytes on identical records.

Decode both native controls exactly. Record compressed-byte differences as
diagnostics; this bounded operation establishes no stage timing or MFU.
"""
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_ans_input_reuse_probe as parent
except ImportError:
    import large_sft_ans_input_reuse_probe as parent


class Backend(parent.records.Backend):
    def __init__(self,plan):
        super().__init__(plan)
        self.comparisons=[]

    def encode(self,torch,value):
        controls=[]
        for _ in range(2):
            packed,metadata=parent.records.parent.Backend.encode(self,torch,value)
            decoded=self.decode(torch,packed,metadata,['gate','up'])
            expected=value.split([metadata['tokens']*width for _,width in parent.records.parent.scope['FIELDS']])
            assert all(torch.equal(decoded[name].view(torch.int16),part.view(torch.int16))
                for name,part in zip(('gate','up'),expected[:2]))
            controls.append(packed.cpu())
        packed,metadata=super().encode(torch,value)
        candidate=packed.cpu()
        assert all(x.numel()==candidate.numel() for x in controls)
        row=dict(device=self.device,tokens=metadata['tokens'],bytes=packed.numel(),comparisons=[])
        for name,a,b in (('native_repeat',controls[0],controls[1]),('reuse_vs_native0',candidate,controls[0]),
                         ('reuse_vs_native1',candidate,controls[1])):
            differences=(a!=b).nonzero().flatten()
            offsets=differences[:32].tolist()
            row['comparisons'].append(dict(name=name,different_bytes=differences.numel(),
                first_offsets=offsets,first_values_a=a[offsets].tolist(),first_values_b=b[offsets].tolist(),
                first=None if differences.numel()==0 else differences[0].item(),
                last=None if differences.numel()==0 else differences[-1].item(),
                fields=[dict(name=f['name'],offset=f['offset'],bytes=f['bytes'],
                    different_bytes=int((a[f['offset']:f['offset']+f['bytes']]!=b[f['offset']:f['offset']+f['bytes']]).sum()))
                    for f in metadata['fields']]))
        self.comparisons.append(row)
        return packed,metadata

    def close(self):return {**super().close(),'compressed_byte_repeatability':self.comparisons}


fields=SimpleNamespace(**{**vars(parent.fields),'Backend':Backend})


def validate(plan):
    parent.validate(plan)
    assert plan['ANS_native_repeated_compressed_byte_diagnostic'] is True
    return plan


run=FunctionType(parent.run.__code__,{**parent.run.__globals__,'fields':fields,
    '__file__':__file__,'__doc__':__doc__},'run')
main=FunctionType(parent.main.__code__,{**parent.main.__globals__,'validate':validate,'run':run,
    '__file__':__file__,'__doc__':__doc__},'main')


if __name__=='__main__':main()
