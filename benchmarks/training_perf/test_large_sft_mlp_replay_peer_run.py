import pytest

from benchmarks.training_perf import large_sft_mlp_replay_peer_run as candidate
from benchmarks.training_perf.test_large_sft_paired_mlp import (
    test_complete_natural_document_forward_and_input_gradient_match_original_tiles as check_partial)


def test_backward_useful_work_moves_once_and_forward_is_unchanged():
    original = {i:[100000000000000,200000000000000] for i in range(60)}
    outputs = [candidate.redistribute(original,rank) for rank in range(6)]
    for layer in range(60):
        assert sum(out[layer][0] for out in outputs) == 6*original[layer][0]
        assert sum(out[layer][1] for out in outputs) == 6*original[layer][1]
        assert all(out[layer][0] == original[layer][0] for out in outputs)
        assert outputs[2][layer][1] < original[layer][1] < outputs[0][layer][1]


@pytest.mark.parametrize('tokens',[468,25600])
def test_partial_pair_forward_preserves_native_outputs_and_gradients(monkeypatch,tokens):
    selected = candidate.paired_binding()
    forward = selected.__wrapped__.__globals__['forward']
    monkeypatch.setattr(candidate.paired,'forward',forward)
    check_partial(tokens)


def test_scope_restores_paired_factory_and_copied_rank_after_failure():
    score = candidate.parent.parent.parent
    composed = candidate.transport.cache_run.composed
    originals = score.make_run,candidate.paired.binding,composed.rank_main
    with pytest.raises(RuntimeError,match='retained failure'):
        with candidate.scoped({}):
            assert score.make_run is not originals[0]
            assert candidate.paired.binding is not originals[1]
            assert composed.rank_main is not originals[2]
            raise RuntimeError('retained failure')
    assert (score.make_run,candidate.paired.binding,composed.rank_main) == originals
