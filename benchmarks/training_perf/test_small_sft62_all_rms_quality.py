"""Higher-precision and heldout quality qualify accuracy; norm spread is retained."""
import inspect

import small_sft62_all_rms_quality as candidate


def test_quality_failure_cannot_be_hidden_by_matching_norms():
    assert not candidate.quality_accepts(dict(heldout_noninferiority_pass=False,
                                             gradient_norm_screen_5pct_pass=True))
    assert candidate.quality_accepts(dict(heldout_noninferiority_pass=True,
                                         gradient_norm_screen_5pct_pass=False))


def test_both_seeds_and_all_original_quality_cost_controls_preserved():
    source = candidate.main_source()
    original = inspect.getsource(candidate.placement.original.main)
    restored = source.replace('if not _quality_accepts(row):',
        "if not row['heldout_noninferiority_pass'] or not row['gradient_norm_screen_5pct_pass']:")
    restored = restored.replace('Original heldout noninferiority failed; no promotion',
        'Original quality or5percent norm screen failed; no promotion')
    assert restored == original
    assert "gradient_norm_trajectory=norms" in source
    assert 'for seed in (7,11)' in source or 'for seed in (7, 11)' in source
    compile(source,'original-two-seed-with-diagnostic-norms','exec')
