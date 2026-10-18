"""Direct exact gate/up ANS encoding without a discarded down stream/copy.

Accept the original full MLP input record, preserving the cache put contract.
Only gate/up planes enter the native batch and final compact allocation.
The already qualified two-field decoder and native-owner guards are retained.
"""
import inspect
import textwrap

try:
    from . import large_sft_ans_gate_up_records as parent
except ImportError:
    import large_sft_ans_gate_up_records as parent

Original=parent.Original
FIELDS=parent.FIELDS
FORMAT=parent.FORMAT
layout=parent.layout


def encode_source():
    original=textwrap.dedent(inspect.getsource(Original.encode))
    seams=[('wire = [planes.pack(torch, part) for part in parts]',
            'wire = [planes.pack(torch, part) for part in parts[:2]]'),
        ('native = [encoded[index] for index in range(3)]',
         'native = [encoded[index] for index in range(2)]')]
    changed=original
    for before,after in seams:
        assert changed.count(before)==1,before
        changed=changed.replace(before,after,1)
    inverse=changed
    for before,after in reversed(seams):inverse=inverse.replace(after,before,1)
    assert inverse==original
    return changed


scope={**Original.encode.__globals__,'layout':layout}
exec(compile(encode_source(),__file__+':only_two_native_fields_and_final_copy','exec'),scope)


class Backend(Original):
    encode=scope['encode']
    decode=parent.Backend.decode

    def close(self):
        return {**Original.close(self),'retained_GPU_fields':['gate','up'],'raw_host_field':'down',
            'transient_three_field_encoder':False,'discarded_encoded_down_bytes':0,
            'native_field_encode_batch_size':2}
