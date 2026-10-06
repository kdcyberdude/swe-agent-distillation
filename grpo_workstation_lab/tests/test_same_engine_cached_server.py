"""CPU checks for the cached bridge's exact first-action decode wiring."""

import json
from pathlib import Path
import sys

import pytest
import torch
import transformers

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / "adapters"))
import same_engine_cached_server as cached


def test_cached_decode_advances_absolute_positions_and_preserves_raw_scores(monkeypatch):
    class Layer:
        def __init__(self):
            self.keys = torch.zeros(1, 1, 0, 1)

    class Cache:
        def __init__(self, config):
            self.is_sliding = [True, False]
            self.layers = [Layer(), Layer()]
            self.length = 0

        def get_seq_length(self):
            return self.length

    class Policy:
        config = type("Config", (), {"layer_types": ["sliding_attention",
                                             "full_attention"], "sliding_window": 1024})()

    class TorchCPU:
        no_grad = torch.no_grad
        multinomial = torch.multinomial
        long = torch.long

        @staticmethod
        def tensor(value, **kwargs):
            kwargs.pop("device", None)
            return torch.tensor(value, **kwargs)

        @staticmethod
        def Generator(device):
            return torch.Generator(device="cpu")

    class Dist:
        def broadcast_object_list(self, selected, src):
            assert src == 0 and type(selected[0]) is int

        def all_gather_object(self, rows, local):
            for rank in range(6):
                rows[rank] = dict(local, rank=rank)

    seen = []

    def next_scores(policy, input_ids, *, cache, position):
        seen.append((input_ids.tolist(), position))
        cache.length = position + input_ids.shape[1]
        cache.layers[0].keys = torch.zeros(1, 1, min(1023, cache.length), 1)
        cache.layers[1].keys = torch.zeros(1, 1, cache.length, 1)
        return torch.log_softmax(torch.tensor([1., 2., 3.]), dim=0)

    monkeypatch.setattr(transformers, "DynamicCache", Cache)
    monkeypatch.setattr(cached, "install_cache_forward", lambda policy: None)
    monkeypatch.setattr(cached, "next_logprobs", next_scores)
    monkeypatch.setattr(cached.bridge, "_generation_gate", lambda *args: None)
    monkeypatch.setattr(cached.bridge, "memory_gate", lambda *args: None)
    monkeypatch.setattr(cached, "MAX_OUTPUT", 3)
    ids, raw, sampled, rows = cached.generate_all(
        Policy(), Dist(), TorchCPU(), 0, [7] * 1302, set(), 0.)
    assert len(ids) == len(raw) == len(sampled) == 3
    assert seen[0] == ([[7] * 1302], 0)
    assert seen[1] == ([[ids[0]]], 1302)
    assert seen[2] == ([[ids[1]]], 1303)
    expected = torch.log_softmax(torch.tensor([1., 2., 3.]), dim=0)
    assert raw == [float(expected[token]) for token in ids]
    assert all(abs(a - b) < 1e-6 for a, b in zip(raw, sampled))
    assert all(row["ids"] == ids and row["raw"] == raw and
               row["cache_sequence_length"] == 1304 and
               row["cache_key_lengths"] == [1023, 1304] for row in rows)


def test_manifest_requires_exact_qat_zero_adapter_and_keeps_length_ceiling(tmp_path, monkeypatch):
    row = {"id": "SAMEENGCACHESERVE0",
           "frozen_first_input_sha256": cached.bridge.INPUT_SHA,
           "base_sha256": cached.bridge.BASE_SHA,
           "neutral_sampling": cached.bridge.NEUTRAL_SAMPLING,
           "maximum_generated_tokens": 256, "max_model_len": 65536,
           "input_token_ceiling": 32768, "output_token_ceiling": 32768,
           "policy_condition": "zero_adapter", "qualified_for_optimizer": False,
           "long_context_qualified": False,
           "code_sha256": {name: cached.bridge.file_sha(cached.bridge.ROOT / name)
                           for name in cached.SOURCE_NAMES}}
    path = tmp_path / "manifest.json"
    monkeypatch.setattr(cached, "MANIFEST", path)
    path.write_text(json.dumps(row))
    assert cached.validate_code_pins() == row
    for key, wrong in (("base_sha256", "other"), ("policy_condition", "nonzero_adapter"),
                       ("max_model_len", 2048), ("qualified_for_optimizer", True)):
        altered = dict(row, **{key: wrong})
        path.write_text(json.dumps(altered))
        with pytest.raises(ValueError, match="manifest differs"):
            cached.validate_code_pins()
