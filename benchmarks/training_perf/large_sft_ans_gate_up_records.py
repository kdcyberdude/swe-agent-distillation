"""Exact aligned gate/up records; down remains a raw host field.

The first prototype reuses the qualified three-field encoder transiently,
copies an independently owned gate/up prefix, and discards compressed down.
This saves retained bytes, not compression work. All native parents and
compute-stream lifetime guards remain inherited.
"""
import inspect
import textwrap

try:
    from . import large_sft_ans_field_records as parent
except ImportError:
    import large_sft_ans_field_records as parent

Original=parent.Backend
FIELDS=parent.FIELDS[:2]
FORMAT='ANS_sign_mantissa_exponent_gate_up_v1'


def layout(tokens,sizes):
    assert len(sizes)==2
    row=parent.layout(tokens,[*sizes,1])
    down=row['fields'].pop()
    row.update(format=FORMAT,values=tokens*43008,bytes=down['offset'])
    return row


def decode_source():
    original=textwrap.dedent(inspect.getsource(Original.decode))
    before="'ANS_sign_mantissa_exponent_fields_v1'"
    after=repr(FORMAT)
    assert original.count(before)==1
    changed=original.replace(before,after,1)
    assert changed.replace(after,before,1)==original
    return changed


scope={**Original.decode.__globals__,'FIELDS':FIELDS,'layout':layout}
exec(compile(decode_source(),__file__+':same_decode_only_gate_up_layout','exec'),scope)


class Backend(Original):
    decode=scope['decode']

    def __init__(self,plan):
        super().__init__(plan)
        self.discarded_down_bytes=0

    def encode(self,torch,value):
        full,original=Original.encode(self,torch,value)
        metadata=layout(original['tokens'],[field['bytes'] for field in original['fields'][:2]])
        assert metadata['bytes']==original['fields'][2]['offset']
        packed=full[:metadata['bytes']].clone()
        metadata['packed_version']=packed._version
        discarded=full.numel()-packed.numel()
        self.bytes-=discarded
        self.discarded_down_bytes+=discarded
        down=original['fields'][2]['bytes']
        self.padding_bytes-=(down+15)//16*16-down
        return packed,metadata

    def close(self):
        return {**Original.close(self),
            'retained_GPU_fields':['gate','up'],'raw_host_field':'down',
            'transient_three_field_encoder':True,'discarded_encoded_down_bytes':self.discarded_down_bytes}
