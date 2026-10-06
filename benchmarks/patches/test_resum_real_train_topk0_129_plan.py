"""CPU-only gates for the fresh #129 top_k=0 diagnostic planner."""

import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).with_name("resum_real_train_topk0_129_plan.py")
spec = importlib.util.spec_from_file_location("topk0_plan", SCRIPT)
plan = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plan)


def fixture_batch(tmp_path, monkeypatch):
    batch = tmp_path / "training_collection_rich_4079_topk0_v1/base-rich-4079"
    batch.mkdir(parents=True)
    monkeypatch.setattr(plan, "BATCH", batch)
    original = plan.ROOT / "benchmarks/results/resum/training_collection_rich_4079_topk0_v1/base-rich-4079"
    for name in ("collection_manifest.json", "launch_manifest.json", "server_config.json",
                 "server_invocation.json", "server_startup.log"):
        (batch / name).write_bytes((original / name).read_bytes())
    manifest = plan.read_json(batch / "collection_manifest.json")
    launch = plan.read_json(batch / "launch_manifest.json")
    launch["output_root"] = str(batch.parent)
    (batch / "launch_manifest.json").write_text(json.dumps(launch))
    records = []
    for job in manifest["jobs"]:
        seed = job["seed"]
        run = batch / "rich_4079" / f"seed_{seed}"
        run.mkdir(parents=True)
        job["run_dir"] = str(run)
        (run / "server_config.json").write_bytes((batch / "server_config.json").read_bytes())
        result = {"status": "complete", "instance_id": "rich_4079", "model": "gemma-4-31b-it",
                  "rollout_id": f"rich_4079/seed_{seed}",
                  "policy_version": "base", "policy_base": "gemma-4-31b-it",
                  "sampling": {"seed": seed},
                  "server_config_sha256": plan.SERVER_CONFIG_SHA256,
                  "verification": {"resolved": seed % 2 == 0}}
        (run / "result.json").write_text(json.dumps(result))
        (run / "training_calls.jsonl").write_text(json.dumps({"rollout_id": result["rollout_id"]}) + "\n")
        records.append({"seed": seed})
    (batch / "collection_manifest.json").write_text(json.dumps(manifest))
    (batch / "prepared_rollouts.json").write_text(json.dumps(records))
    monkeypatch.setattr(plan.prior.training, "prepare_rollouts",
                        lambda args: args.output.write_text(json.dumps(records)))
    return batch


def test_missing_prepared_json_is_incomplete(tmp_path, monkeypatch):
    batch = fixture_batch(tmp_path, monkeypatch)
    (batch / "prepared_rollouts.json").unlink()
    with pytest.raises(ValueError, match="incomplete"):
        plan.check_batch()


def test_fresh_batch_checks_effective_topk_and_exact_capture(tmp_path, monkeypatch):
    batch = fixture_batch(tmp_path, monkeypatch)
    prepared, _ = plan.check_batch()
    assert prepared == batch / "prepared_rollouts.json"
    log = batch / "server_startup.log"
    log.write_text(log.read_text().replace("'top_k': 0", "'top_k': 64"))
    with pytest.raises(ValueError, match="effective top_k=0"):
        plan.check_batch()


def test_rejects_old_topk64_configuration_and_mismatched_captures(tmp_path, monkeypatch):
    batch = fixture_batch(tmp_path, monkeypatch)
    config = plan.read_json(batch / "server_config.json")
    index = config["argv"].index("--override-generation-config") + 1
    config["argv"][index] = '{"top_k":64}'
    (batch / "server_config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="provenance differs"):
        plan.check_batch()
    original = plan.ROOT / "benchmarks/results/resum/training_collection_rich_4079_topk0_v1/base-rich-4079/server_config.json"
    (batch / "server_config.json").write_bytes(original.read_bytes())
    monkeypatch.setattr(plan.prior.training, "prepare_rollouts",
                        lambda args: args.output.write_text('[]'))
    with pytest.raises(ValueError, match="Prepared JSON differs"):
        plan.check_batch()


def test_command_reuses_bounded_rank32_train_step(tmp_path):
    argv = plan.prior.command(tmp_path / "prepared.json", tmp_path / "base", tmp_path / "new-output")
    assert argv[:2] == ["systemd-run", "--user"]
    for arg in ("--property=MemoryMax=224G", "--property=MemorySwapMax=0",
                "--property=RuntimeMaxSec=86400", "--setenv=CUDA_VISIBLE_DEVICES=0,1,5",
                "--nproc_per_node=3", "--rank", "32", "--diagnostic-one-task-group",
                "--skip-zero-advantage-segments", "--capture-post-update-hf"):
        assert arg in argv
