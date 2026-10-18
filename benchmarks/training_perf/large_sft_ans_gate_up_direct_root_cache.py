"""Scope the direct two-field encoder inside the exact raw-down root cache."""
from contextlib import contextmanager

try:
    from . import large_sft_ans_gate_up_root_cache as parent
    from . import large_sft_ans_gate_up_direct_records as records
except ImportError:
    import large_sft_ans_gate_up_root_cache as parent
    import large_sft_ans_gate_up_direct_records as records


@contextmanager
def binding(plan,*,debug=True):
    original=parent.records
    assert original.Original is records.Original and not parent.base.BOUND
    parent.records=records
    proof={}
    try:
        with parent.binding(plan,debug=debug) as proof:
            yield proof
    finally:
        assert parent.records is records
        parent.records=original
        proof['direct_gate_up_backend_source_restored']=True
