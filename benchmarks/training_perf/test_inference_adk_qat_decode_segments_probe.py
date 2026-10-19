import pytest

from inference_adk_qat_decode_segments_probe import SEGMENTS, validate_layout

META = dict(sliding_window=[-1, -1], scale=1., logits_soft_cap=0)


def test_all_declared_candidates_preserve_the_original_global_layout():
    for batch in (64, 128):
        for segments in SEGMENTS:
            validate_layout(batch, 8, 1, 512, segments, META)


@pytest.mark.parametrize('arguments', [(32, 8, 1, 512, 16, META), (64, 8, 1, 256, 16, META),
    (64, 8, 2, 512, 16, META), (64, 8, 1, 512, 3, META),
    (64, 8, 1, 512, 16, dict(META, sliding_window=[511, 0])),
    (64, 8, 1, 512, 16, dict(META, scale=.5)), (64, 8, 1, 512, 16, dict(META, logits_soft_cap=30))])
def test_out_of_scope_attention_is_rejected(arguments):
    with pytest.raises(ValueError):
        validate_layout(*arguments)
