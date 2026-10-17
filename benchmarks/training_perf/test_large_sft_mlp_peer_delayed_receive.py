from benchmarks.training_perf import test_large_sft_mlp_peer as original
from benchmarks.training_perf import large_sft_mlp_peer_delayed_receive as candidate


def test_delayed_receive_full_documents_and_independent_gradients(monkeypatch):
    monkeypatch.setattr(original,'peer',candidate)
    original.test_two_documents_forward_replay_and_backward_are_independent()
