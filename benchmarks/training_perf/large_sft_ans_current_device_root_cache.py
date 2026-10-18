"""Scope the constructor-qualified current-device backend in the root cache."""
from contextlib import contextmanager
from types import SimpleNamespace

try:
    from . import large_sft_ans_gate_up_direct_root_cache as parent
    from . import large_sft_ans_current_device_records_v2 as current
except ImportError:
    import large_sft_ans_gate_up_direct_root_cache as parent
    import large_sft_ans_current_device_records_v2 as current

records=SimpleNamespace(**{**vars(parent.records),'Backend':current.Backend})


@contextmanager
def binding(plan,*,debug=True):
    original=parent.records
    assert original is current.parent.parent and not parent.parent.base.BOUND
    parent.records=records
    proof={}
    try:
        with parent.binding(plan,debug=debug) as proof:yield proof
    finally:
        assert parent.records is records
        parent.records=original
        proof['current_device_backend_source_restored']=True
