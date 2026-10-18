"""Keep dispatch/storage guards paired and every arithmetic helper unchanged."""
from pathlib import Path
import pytest
try:
    from . import small_sft_flashinfer_single_vo as candidate
except ImportError:
    import small_sft_flashinfer_single_vo as candidate

P=Path(__file__).resolve().parents[2]/'benchmarks/.venv/lib/python3.12/site-packages/flashinfer/data/include/flashinfer/attention/prefill.cuh'


def test_private_guards_inverse_and_helpers_are_unchanged():
    source=P.read_text();changed=candidate.rewrite(source)
    assert P.read_text()==source and changed!=source
    # Both the fixed shared-memory budget and kernel helper selection must opt in.
    assert changed.count('USE_SINGLE_PREFILL_SOFTMAX_VO_SPLIT')==source.count('USE_SINGLE_PREFILL_SOFTMAX_VO_SPLIT')
    for name in ('vosplit_softmax_store_p','vosplit_compute_pv','vosplit_write_o'):
        assert changed[changed.rindex('void '+name):]==source[source.rindex('void '+name):]
    inverse=changed
    for before,after in reversed(candidate.EDITS):inverse=inverse.replace(after,before,1)
    assert inverse==source


@pytest.mark.parametrize('index',[0,1])
def test_stale_guard_fails_before_writing_or_compilation(index):
    source=P.read_text();before,_=candidate.EDITS[index]
    with pytest.raises(ValueError,match='Exact installed'):candidate.rewrite(source.replace(before,'stale_guard',1))
