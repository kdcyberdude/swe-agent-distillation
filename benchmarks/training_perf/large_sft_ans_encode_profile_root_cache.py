"""Scope the host-clock observer inside the unchanged direct root cache."""
from contextlib import contextmanager
from types import SimpleNamespace

try:
    from . import large_sft_ans_gate_up_direct_root_cache as parent
    from . import large_sft_ans_encode_profile as profile
except ImportError:
    import large_sft_ans_gate_up_direct_root_cache as parent
    import large_sft_ans_encode_profile as profile

records=SimpleNamespace(**{**vars(parent.records),'Backend':profile.Backend})


@contextmanager
def binding(plan,*,debug=True):
    original=parent.records
    assert original is profile.parent and not parent.parent.base.BOUND
    parent.records=records
    proof={}
    try:
        with parent.binding(plan,debug=debug) as proof:yield proof
    finally:
        assert parent.records is records
        parent.records=original
        proof['encode_profile_backend_source_restored']=True
