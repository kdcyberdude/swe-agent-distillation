"""Scope stable ANS input storage inside the unchanged raw-down cache."""
from contextlib import contextmanager
from types import SimpleNamespace

try:
    from . import large_sft_ans_gate_up_direct_root_cache as parent
    from . import large_sft_ans_input_reuse_records as reuse
except ImportError:
    import large_sft_ans_gate_up_direct_root_cache as parent
    import large_sft_ans_input_reuse_records as reuse

records=SimpleNamespace(**{**vars(parent.records),'Backend':reuse.Backend})


@contextmanager
def binding(plan,*,debug=True):
    original=parent.records
    assert original is reuse.parent and not parent.parent.base.BOUND
    parent.records=records
    proof={}
    try:
        with parent.binding(plan,debug=debug) as proof:yield proof
    finally:
        assert parent.records is records
        parent.records=original
        proof['input_reuse_backend_source_restored']=True
