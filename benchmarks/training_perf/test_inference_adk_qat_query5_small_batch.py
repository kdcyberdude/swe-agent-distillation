import pytest

from inference_adk_qat_query5_small_batch import geometry


@pytest.mark.parametrize('contexts', [8, 16, 24, 32])
def test_all_contexts_keep_the_original_full_prefix_and_causal_tail(contexts):
    lengths, rows = geometry(contexts)
    assert lengths == [31485] * contexts
    assert len(rows) == 5 * contexts
    for index, length in enumerate(lengths):
        assert rows[index * 5:(index + 1) * 5] == list(range(length - 5, length))


@pytest.mark.parametrize('contexts,tokens', [(64, 31485), (24, 8192), (0, 31485)])
def test_rejects_undeclared_batches_and_short_prefixes(contexts, tokens):
    with pytest.raises(ValueError):
        geometry(contexts, tokens)
