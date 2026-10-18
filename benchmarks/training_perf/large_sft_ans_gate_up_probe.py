"""All-word/actual-packet proof for compact gate/up GPU records.

Raw down is excluded from the GPU record and must be rejected as a GPU read.
This debug operation proof does not qualify stage memory, speed or quality.
"""
import inspect
from types import FunctionType

try:
    from . import large_sft_ans_fields_probe as parent
    from . import large_sft_ans_gate_up_records as fields
except ImportError:
    import large_sft_ans_fields_probe as parent
    import large_sft_ans_gate_up_records as fields


def validate(plan):
    parent.validate(plan)
    assert plan['ANS_gate_up_record_proof'] is True
    return plan


def source():
    original=inspect.getsource(parent.run)
    seams=[
        ("schema='large_sft_ANS_field_record_operation_v1'","schema='large_sft_ANS_gate_up_record_operation_v1'"),
        ('for name,_ in fields.FIELDS','for name,_ in _full_fields'),
        ('for _,width in fields.FIELDS','for _,width in _full_fields'),
        ("(['down'],['gate','up'],['up'],['gate','up','down'])","(['gate'],['up'],['gate','up'],['up','gate'])"),
        ("(bad,bad_metadata,['down'])","(bad,bad_metadata,['gate'])"),
        ("(packed,{**metadata,'bytes':metadata['bytes']+1},['down'])","(packed,{**metadata,'bytes':metadata['bytes']+1},['gate'])"),
        ("cases.append((misaligned,{**metadata,'packed_version':misaligned._version},['down']))",
         "cases.append((misaligned,{**metadata,'packed_version':misaligned._version},['gate']))\n"
         "                cases.append((packed,metadata,['down']))"),
        ('invalid_record_controls=5','invalid_record_controls=6')]
    changed=original
    for before,after in seams:
        assert changed.count(before)==1,before
        changed=changed.replace(before,after,1)
    inverse=changed
    for before,after in reversed(seams):inverse=inverse.replace(after,before,1)
    assert inverse==original
    return changed


scope={**vars(parent),'__file__':__file__,'__doc__':__doc__,'fields':fields,'_full_fields':parent.fields.FIELDS}
exec(compile(source(),__file__+':same_record_proof_gate_up_only','exec'),scope)
run=scope['run']
main=FunctionType(parent.main.__code__,{**parent.main.__globals__,'validate':validate,'run':run,
    '__file__':__file__,'__doc__':__doc__},'main')


if __name__=='__main__':main()
