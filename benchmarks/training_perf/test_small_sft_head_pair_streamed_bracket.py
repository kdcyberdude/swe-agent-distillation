"""The prepared bracket keeps native controls and backward-only packet accounting."""
from pathlib import Path

import small_sft_head_pair_streamed_bracket as candidate


def test_only_streamed_backward_candidate_changes_in_existing_controller():
    source = candidate.controller(Path(candidate.parent.parent.__file__).read_text())
    compile(source,'streamed-backward-bracket','exec')
    assert "'small_sft_head_pair_streamed_model_run.py' if cached else 'small_sft_residual_rms_model_run.py'" in source
    assert 'delta <= .05' in source and 'saving >= FLOOR_SECONDS' in source
    assert '((3*n,n) if rank in (2,3,4) else (n,3*n))' in candidate.source
    assert candidate.source.replace('((3*n,n) if rank in (2,3,4) else (n,3*n))',
        '((2*n,3*n) if rank in (2,3,4) else (3*n,2*n))') == candidate.inspect_source.getsource(candidate.parent.inspect)
