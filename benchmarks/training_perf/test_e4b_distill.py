"""CPU checks for the independent E4B distillation pilot."""
import copy
import json
from pathlib import Path
import signal
import sys
import time
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e4b_distill as distill


def row(ids=(1, 2, 3, 4, 5), start=3, repo="owner/train", task="train-1"):
    return {"input_ids": list(ids), "loss_start": start, "token_count": len(ids),
            "target_tokens": len(ids) - start, "serialization_version": "adk-native-prefix-v2",
            "source": {"repo": repo, "instance_id": task, "record_id": task + "-record",
                       "protocol_conversion_version": "mini-bash-to-adk-v1",
                       "verification": "publisher_resolved_not_locally_replayed"}}


class TinyCausalModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.adapter = torch.nn.Parameter(torch.arange(56, dtype=torch.float32).view(7, 8) / 31)
        self.seen = []

    def forward(self, input_ids, *, logits_to_keep, use_cache):
        self.seen.append((input_ids.tolist(), logits_to_keep, use_cache))
        # Include preceding context, so dropping the masked prefix changes loss.
        logits = self.adapter[input_ids.cumsum(-1) % 7]
        return SimpleNamespace(logits=logits[:, -logits_to_keep:])


def ordinary_loss(model, item):
    ids = torch.tensor(item["input_ids"])
    logits = model.adapter[ids[:-1].cumsum(-1) % 7]
    labels = ids[1:].clone()
    labels[:item["loss_start"] - 1] = -100
    return torch.nn.functional.cross_entropy(logits, labels, reduction="sum")


def test_retained_logits_match_full_causal_shift_and_mask():
    model, item = TinyCausalModel(), row()
    actual = distill.masked_loss_sum(model, item, "cpu")
    expected = ordinary_loss(model, item)
    torch.testing.assert_close(actual, expected)
    actual.backward()
    assert model.seen == [([[1, 2, 3, 4]], 2, False)]
    assert torch.count_nonzero(model.adapter.grad) > 0


def test_actual_accumulation_batch_is_target_token_weighted():
    model, reference = TinyCausalModel(), TinyCausalModel()
    items = [row(start=4), row(ids=(2, 1, 3, 2, 4, 6), start=2)]
    expected = sum(ordinary_loss(reference, item) for item in items) / 5
    expected.backward()
    result = distill.backward_batch(model, items, "cpu")
    torch.testing.assert_close(model.adapter.grad, reference.adapter.grad)
    assert result["target_tokens"] == 5
    assert result["input_tokens"] == 11
    assert result["nll"] == pytest.approx(expected.item())
    per_window_mean = sum(ordinary_loss(TinyCausalModel(), item).item() / item["target_tokens"]
                          for item in items) / 2
    assert result["nll"] != pytest.approx(per_window_mean)


def write_rows(path, items):
    path.write_text("".join(json.dumps(item) + "\n" for item in items))


def test_cohorts_keep_full_context_and_label_short_smoke(tmp_path):
    train, valid, output = tmp_path / "train.jsonl", tmp_path / "valid.jsonl", tmp_path / "out"
    write_rows(train, [row(), row(ids=[1] * 32768, start=32767, repo="owner/long", task="train-2")])
    write_rows(valid, [row(repo="owner/valid", task="valid-1")])
    all_train, _, summary = distill.load_cohorts(train, valid, output)
    assert len(all_train) == 2
    assert summary["train"]["input_tokens"] == 32773
    short_train, _, summary = distill.load_cohorts(train, valid, output, smoke_max_tokens=8)
    assert len(short_train) == 1
    assert summary["train"]["excluded_smoke_rows"] == 1
    assert summary["train"]["tasks"] == ["train-1"]
    assert summary["train"]["repositories"] == ["owner/train"]


@pytest.mark.parametrize("change", [
    {"loss_start": 0}, {"loss_start": 5}, {"loss_start": True}, {"target_tokens": 1},
    {"token_count": 4}, {"input_ids": [1, -1, 3, 4, 5]},
    {"input_ids": [1, True, 3, 4, 5]}, {"input_ids": [1] * 32769},
    {"source": {"repo": "owner/train"}},
    {"serialization_version": "old-unmatched-prefix"},
])
def test_reject_bad_tokens_masks_and_source(tmp_path, change):
    train, valid = tmp_path / "train.jsonl", tmp_path / "valid.jsonl"
    item = row()
    item.update(copy.deepcopy(change))
    write_rows(train, [item])
    write_rows(valid, [row(repo="owner/valid", task="valid-1")])
    with pytest.raises(ValueError):
        distill.load_cohorts(train, valid, tmp_path / "out")


@pytest.mark.parametrize("repo,task", [("owner/train", "valid-1"), ("owner/valid", "train-2")])
def test_disjoint_repository_and_task_checks_precede_smoke_filter(tmp_path, repo, task):
    train, valid = tmp_path / "train.jsonl", tmp_path / "valid.jsonl"
    write_rows(train, [row(), row(ids=[1] * 20, repo=repo, task=task)])
    write_rows(valid, [row(repo="owner/valid", task="valid-1")])
    with pytest.raises(ValueError, match="overlap"):
        distill.load_cohorts(train, valid, tmp_path / "out", smoke_max_tokens=8)


def test_no_input_output_path_overlap(tmp_path):
    train, valid = tmp_path / "train.jsonl", tmp_path / "valid.jsonl"
    write_rows(train, [row()])
    write_rows(valid, [row(repo="owner/valid", task="valid-1")])
    for output in (train, tmp_path):
        with pytest.raises(ValueError, match="overlap"):
            distill.load_cohorts(train, valid, output)


def test_validation_is_token_weighted_and_restores_training_mode():
    model = TinyCausalModel()
    items = [row(start=4), row(ids=(2, 1, 3, 2, 4, 6), start=2)]
    result = distill.evaluate(model, items, "cpu")
    expected = sum(ordinary_loss(model, item).item() for item in items) / 5
    assert result["nll"] == pytest.approx(expected)
    assert result["target_tokens"] == 5
    assert model.training and model.adapter.grad is None


def runtime_args(tmp_path, monkeypatch):
    base = tmp_path / "base"
    base.mkdir()
    (base / "config.json").write_text("{}")
    monkeypatch.setattr(distill, "BASE", base)
    train, valid = tmp_path / "train.jsonl", tmp_path / "valid.jsonl"
    write_rows(train, [row()])
    write_rows(valid, [row(repo="owner/valid", task="valid-1")])
    return SimpleNamespace(base=base, train=train, validation=valid, output=tmp_path / "out",
                           max_steps=1, max_seconds=10, effective_batch=4, smoke_max_tokens=0)


def test_input_failure_retains_hashes_and_events(tmp_path, monkeypatch):
    args = runtime_args(tmp_path, monkeypatch)
    bad = row()
    bad["loss_start"] = 0
    write_rows(args.train, [bad])
    with pytest.raises(ValueError, match="invalid tokens"):
        distill.run(args)
    manifest = json.loads((args.output / "manifest.json").read_text())
    assert manifest["status"] == "failed"
    assert manifest["sha256"]["train"] == distill.sha256(args.train)
    assert manifest["sha256"]["source"] == distill.sha256(distill.__file__)
    assert manifest["optimizer_steps"] == 0 and manifest["adapter_checkpoint"] is None
    events = [json.loads(line) for line in (args.output / "events.jsonl").read_text().splitlines()]
    assert [event["event"] for event in events] == ["started", "failed"]


def test_wall_clock_deadline_preserves_partial_manifest(tmp_path, monkeypatch):
    args = runtime_args(tmp_path, monkeypatch)
    args.max_seconds = 0.05
    previous_handler = signal.getsignal(signal.SIGALRM)
    monkeypatch.setattr(distill, "load_cohorts", lambda *args: time.sleep(1))
    with pytest.raises(TimeoutError, match="budget exhausted"):
        distill.run(args)
    manifest = json.loads((args.output / "manifest.json").read_text())
    assert manifest["status"] == "failed" and "TimeoutError" in manifest["error"]
    assert manifest["elapsed_seconds"] < 1
    assert signal.getsignal(signal.SIGALRM) == previous_handler


def test_nonfinite_loss_fails_before_backward():
    model = TinyCausalModel()
    with torch.no_grad():
        model.adapter.fill_(float("nan"))
    with pytest.raises(FloatingPointError, match="nonfinite"):
        distill.backward_batch(model, [row()], "cpu")
    assert model.adapter.grad is None


def test_peft_accepts_gemma_shared_kv_targets_and_exports(tmp_path, monkeypatch):
    peft = pytest.importorskip("peft")
    from transformers import Gemma4Config, Gemma4ForConditionalGeneration, Gemma4TextConfig
    text = Gemma4TextConfig(
        vocab_size=16, hidden_size=16, intermediate_size=32, num_hidden_layers=4,
        num_attention_heads=2, num_key_value_heads=1, head_dim=8, global_head_dim=8,
        vocab_size_per_layer_input=16, hidden_size_per_layer_input=4,
        layer_types=["sliding_attention", "full_attention"] * 2, sliding_window=8,
        num_kv_shared_layers=2, max_position_embeddings=32, final_logit_softcapping=3.0)
    config = Gemma4Config(text_config=text, vision_config=None, audio_config=None)
    config._attn_implementation = "sdpa"
    tiny = Gemma4ForConditionalGeneration(config)
    monkeypatch.setattr(Gemma4ForConditionalGeneration, "from_pretrained", lambda *args, **kwargs: tiny)
    monkeypatch.setattr(peft.PeftModelForCausalLM, "to", lambda self, *args, **kwargs: self)
    metadata = {"quantization_config": {}, "text_config": text.to_dict()}
    model, targets = distill.load_model(tmp_path, metadata)
    assert len(targets) == 6  # Four Q projections; the last two layers reuse KV.
    distill.backward_batch(model, [row()], "cpu")
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters() if p.requires_grad)
    assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
    model.save_pretrained(tmp_path / "adapter", safe_serialization=True)
    assert (tmp_path / "adapter" / "adapter_config.json").is_file()
    assert (tmp_path / "adapter" / "adapter_model.safetensors").is_file()
