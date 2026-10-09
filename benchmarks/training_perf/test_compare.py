"""Distinguish numeric equality from exact gradient bytes in the promotion gate."""
import json

import pytest
import torch
from safetensors.torch import save_file

from compare import compare


def fixture_report():
    return {"workload": "SFT", "measurement_scope": "fixed fixture", "model": "e2b", "precision": "BF16", "world_size": 1,
              "inputs_sha256": "fixture", "lora_rank": 32, "lora_alpha": 64,
              "model_config_sha256": "config", "uuids": ["GPU-fixture"],
              "per_rank": [{"initial_adapter_sha256": "initial"}],
              "aggregate": [{"loss": 1., "input_tokens_per_second": 100., "joules": 10.}]}


def test_signed_zero_is_not_byte_exact(tmp_path):
    report = fixture_report()
    before, after = [tmp_path / name for name in ("before", "after")]
    for path, zero in [(before, 0.), (after, -0.)]:
        path.mkdir()
        (path / "result.json").write_text(json.dumps(report))
        save_file({"parameter_0": torch.tensor([1., zero], dtype=torch.bfloat16)},
                  str(path / "rank0.gradients.safetensors"))
    result = compare(before, after)
    assert not result["exact_loss_and_gradients"]
    assert not result["per_gpu_gradients"][0]["exact_gradient_bytes"]
    assert result["bf16_diagnostic_tolerance_pass"]


@pytest.mark.parametrize("difference", ["later_gradient", "optimizer_state"])
def test_continuous_gate_checks_later_updates_and_optimizer(tmp_path, difference):
    before, after = [tmp_path / name for name in ("before", "after")]
    for path in (before, after):
        path.mkdir()
        report = fixture_report()
        report["trajectory"] = True
        report["aggregate"] *= 2
        hashes = ["warmup", "first", "second"]
        if path == after and difference == "later_gradient":
            hashes[-1] = "different"
        report["per_rank"][0]["rows"] = [{"gradient_sha256": h} for h in hashes]
        (path / "result.json").write_text(json.dumps(report))
        save_file({"parameter_0": torch.tensor([1.], dtype=torch.bfloat16)},
                  str(path / "rank0.gradients.safetensors"))
        state = {"parameter_0": torch.tensor([1.]), "optimizer_0_step": torch.tensor(2.),
                 "optimizer_0_exp_avg": torch.tensor([0.])}
        if path == after and difference == "optimizer_state":
            state["optimizer_0_exp_avg"] = torch.tensor([-0.])
        save_file(state, str(path / "rank0.training-state.safetensors"))
    result = compare(before, after)
    assert not result["exact_loss_and_gradients"]
    assert not result["bf16_diagnostic_tolerance_pass"]
    assert result["trajectory"]["all_update_gradient_bytes_exact"] == (difference != "later_gradient")
    assert result["trajectory"]["final_adapter_and_optimizer_bytes_exact"] == (difference != "optimizer_state")


def test_rejects_different_update_counts(tmp_path):
    before, after = [tmp_path / name for name in ("before", "after")]
    for path, count in [(before, 1), (after, 2)]:
        path.mkdir()
        report = fixture_report()
        report["aggregate"] *= count
        (path / "result.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="same number"):
        compare(before, after)


def test_profiled_timing_cannot_qualify_a_speed_gain(tmp_path):
    before, after = [tmp_path / name for name in ("before", "after")]
    for path in (before, after):
        path.mkdir()
        report = fixture_report()
        if path == after:
            report["diagnostic_timing"] = True
            report["aggregate"][0]["input_tokens_per_second"] = 10000.
        (path / "result.json").write_text(json.dumps(report))
        save_file({"parameter_0": torch.tensor([1.], dtype=torch.bfloat16)}, str(path / "rank0.gradients.safetensors"))
    result = compare(before, after)
    assert result["exact_loss_and_gradients"]
    assert result["throughput_change_pct"] > 0
    assert not result["eligible_unprofiled_timing"]


@pytest.mark.parametrize("difference", [None, "batch_sha256", "target_tokens", "useful_model_training_flops_estimate", "input_helper_sha256"])
def test_changing_batch_comparison_checks_schedule_and_work(tmp_path, difference):
    before, after = [tmp_path / name for name in ("before", "after")]
    for path in (before, after):
        path.mkdir()
        report = fixture_report()
        report.update(input_schedule_format="sft_varying_batches_v1", input_helper_sha256="helper")
        row = {"batch_index": 0, "batch_sha256": "batch", "input_tokens": 20,
               "target_tokens": 3, "global_input_tokens": 20, "global_target_tokens": 3,
               "useful_model_training_flops_estimate": 1000}
        report["aggregate"][0].update({k: v for k, v in row.items() if not k.startswith("global_")})
        report["per_rank"][0]["rows"] = [row]
        if path == after and difference:
            if difference == "input_helper_sha256":
                report[difference] = "other-helper"
            else:
                row[difference] = "other-batch" if difference == "batch_sha256" else row[difference] + 1
        (path / "result.json").write_text(json.dumps(report))
        save_file({"parameter_0": torch.tensor([1.], dtype=torch.bfloat16)}, str(path / "rank0.gradients.safetensors"))
    if difference:
        with pytest.raises(ValueError, match="Changing-batch"):
            compare(before, after)
    else:
        result = compare(before, after)
        assert result["exact_loss_and_gradients"]
        assert result["quality_scope"].startswith("changing-batch")
