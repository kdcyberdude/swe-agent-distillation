"""CPU checks for the staged pre-update raw-logprob diagnostic."""

import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch


ROOT = Path(__file__).resolve().parents[2]
def load_candidate(tmp_path):
    target = tmp_path / "benchmarks/resum_training.py"
    target.parent.mkdir()
    target.write_bytes((ROOT / "benchmarks/resum_training.py").read_bytes())
    spec = importlib.util.spec_from_file_location("resum_parity_diagnostic_candidate", target)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def make_segment(size, index):
    return SimpleNamespace(input_ids=tuple(range(size)),
                           action_mask=(False,) + (True,) * (size - 1),
                           old_logprobs=(None,) + (-1.,) * (size - 1),
                           resum_segment_index=index)


class Policy:
    training = True
    lm_head = None
    config = SimpleNamespace(final_logit_softcapping=None)

    def eval(self):
        self.training = False

    def train(self, mode):
        self.training = mode

    def __call__(self, ids):
        return torch.zeros((*ids.shape, 1))


@pytest.mark.parametrize("offset,should_fail", [(-0.125, False), (0.125, False), (0.5, True)])
def test_diagnostic_covers_three_segments_and_precedes_gate(
        tmp_path, monkeypatch, capsys, offset, should_fail):
    module = load_candidate(tmp_path)
    monkeypatch.setattr(module, "selected_logprobs",
                        lambda hidden, head, ids, positions, **kwargs:
                        torch.full((len(positions),), -1. + offset))
    rollouts = [SimpleNamespace(task_id="task", rollout_id="r0",
                                segments=(make_segment(3, 0), make_segment(5, 0))),
                SimpleNamespace(task_id="task", rollout_id="r1",
                                segments=(make_segment(4, 1),))]
    policy = Policy()
    if should_fail:
        with pytest.raises(RuntimeError, match="raw logprob drift exceeds limits"):
            module.audit_old_logprobs(policy, rollouts, device="cpu", chunk_size=2,
                                      mean_limit=.25, max_limit=.25)
    else:
        result = module.audit_old_logprobs(policy, rollouts, device="cpu", chunk_size=2,
                                           mean_limit=.25, max_limit=.25)
        assert result["sample_count"] == 3
    assert policy.training
    diagnostic = json.loads(capsys.readouterr().out.strip())
    assert diagnostic["event"] == "pre_update_logprob_parity_diagnostic"
    assert [(sample["resum_segment_index"], len(sample["tokens"]))
            for sample in diagnostic["samples"]] == [(0, 2), (0, 4), (1, 3)]
    for sample in diagnostic["samples"]:
        assert sample["finite_signed_delta_quantiles"] == dict.fromkeys(
            ("p0", "p25", "p50", "p75", "p100"), pytest.approx(offset))
        for token in sample["tokens"]:
            assert token["token_id"] == token["action_position"]
            assert token["vllm_raw_logprob"] == -1.
            assert token["hf_raw_logprob"] == pytest.approx(-1. + offset)
            assert token["signed_delta_hf_minus_vllm"] == pytest.approx(offset)
