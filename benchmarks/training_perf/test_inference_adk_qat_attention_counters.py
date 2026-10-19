import pytest

from inference_adk_qat_attention_counters import geometry


@pytest.mark.parametrize('contexts,queries', [(64, 5), (80, 5), (128, 5), (128, 1)])
def test_every_query_uses_its_original_causal_tail_and_exact_valid_length(contexts, queries):
    lengths, rows = geometry(contexts, queries)
    assert len(lengths) == contexts and len(rows) == contexts * queries
    for i, length in enumerate(lengths):
        assert rows[i * queries:(i + 1) * queries] == list(range(length - queries, length))
    assert min(rows) >= 31485 - 64 and max(rows) < 31485
    assert min(lengths) == 31426 and max(lengths) == 31485


@pytest.mark.parametrize('contexts,queries,tokens', [(63, 5, 31485), (128, 4, 31485), (128, 5, 8192)])
def test_rejects_unqualified_or_short_context_geometry(contexts, queries, tokens):
    with pytest.raises(ValueError):
        geometry(contexts, queries, tokens)
