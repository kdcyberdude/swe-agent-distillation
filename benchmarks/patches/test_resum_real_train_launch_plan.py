"""CPU-only checks for the inactive real train diagnostic planner."""

import importlib.util
import json
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).with_name("resum_real_train_launch_plan.py")
spec = importlib.util.spec_from_file_location("resum_real_train_launch_plan", SCRIPT)
planner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(planner)
FALLBACK_PATCHES = (
    "resum_train_step_one_task_diagnostic_candidate.patch",
    "resum_train_step_skip_zero_advantage_candidate.patch",
    "resum_train_step_rich_4079_stacked_candidate.patch",
    "resum_train_step_parity_coverage_candidate.patch",
    "resum_post_update_hf_capture_candidate.patch",
    "resum_base_rich_4079_collect_candidate.patch",
)


def frozen_sources(tmp_path):
    target = tmp_path / "benchmarks"
    target.mkdir()
    for name, expected in (("resum_training.py", planner.FALLBACK_TRAINER_SHA256),
                           ("resum_collect.py", planner.FALLBACK_COLLECTOR_SHA256)):
        source = planner.ROOT / "benchmarks" / name
        assert planner.sha256(source) == expected
        (target / name).write_bytes(source.read_bytes())
    subprocess.run(["patch", "-s", "--fuzz=0", "-R", "-p1", "-d", str(tmp_path), "-i",
                    str(planner.ROOT / "benchmarks/patches/resum_pre_update_parity_diagnostic_candidate.patch")],
                   check=True)
    for name in reversed(FALLBACK_PATCHES):
        subprocess.run(["patch", "-s", "--fuzz=0", "-R", "-p1", "-d", str(tmp_path), "-i",
                        str(planner.ROOT / "benchmarks/patches" / name)], check=True)
    assert planner.sha256(target / "resum_training.py") == planner.COLLECTION_TRAINER_SHA256
    assert planner.sha256(target / "resum_collect.py") == planner.COLLECTION_COLLECTOR_SHA256
    return target


def records(rewards=(0, 1, 0, 1), compaction=True, task="rich_3067"):
    return [{"task_id": task, "rollout_id": f"{task}-r{i}", "policy_version": "base",
             "policy_base": "gemma-4-31b-it", "policy_precision": "bf16",
             "policy_checkpoint": "frozen-revision", "base_checkpoint_sha256": "a" * 64,
             "reward": reward, "reward_source": "grader",
             "segments": [{"input_ids": [1, 2], "action_mask": [False, True],
                           "old_logprobs": [None, -0.5],
                           "resum_segment_index": (1 if compaction and i == 0 else 0)}]}
            for i, reward in enumerate(rewards)]


def test_rollout_preflight_uses_production_loader(tmp_path, monkeypatch):
    monkeypatch.setattr(planner.training, "require_base_checkpoint", lambda rows, base: "a" * 64)
    path = tmp_path / "four.json"
    path.write_text(json.dumps(records()))
    result = planner.validate_rollouts(path, tmp_path)
    assert result["rollouts"] == 4 and result["compactions"] == 1
    for bad in (records(rewards=(0, 0, 0, 0)), records(compaction=False), records()[:3]):
        path.write_text(json.dumps(bad))
        with pytest.raises(ValueError):
            planner.validate_rollouts(path, tmp_path)


def test_command_is_bounded_and_inactive(tmp_path):
    output = tmp_path / "diag-1"
    argv = planner.command(tmp_path / "four.json", tmp_path / "base", output)
    assert argv[:2] == ["systemd-run", "--user"]
    for arg in ("--property=MemoryMax=224G", "--property=MemorySwapMax=0",
                "--property=RuntimeMaxSec=86400", "--nproc_per_node=3",
                "--diagnostic-one-task-group", "--skip-zero-advantage-segments",
                "--three-5090-rank-train-step", "--attention-backend", "flex_attention",
                "--capture-post-update-hf"):
        assert arg in argv
    output.mkdir()
    with pytest.raises(ValueError, match="already exists"):
        planner.command(tmp_path / "four.json", tmp_path / "base", output)


def test_gpu_preflight_rejects_occupied_selected_gpu(monkeypatch):
    monkeypatch.setattr(planner.training, "host_available_gib", lambda: 200)
    table = "0, GPU-a, NVIDIA GeForce RTX 5090, 32000\n1, GPU-b, NVIDIA GeForce RTX 5090, 32000\n5, GPU-c, NVIDIA GeForce RTX 5090, 32000\n"
    calls = iter((table, "GPU-b, 42, vllm\n"))
    monkeypatch.setattr(planner.subprocess, "check_output", lambda *args, **kwargs: next(calls))
    with pytest.raises(ValueError, match="Compute process"):
        planner.validate_host_and_gpus()


def test_completed_collection_accepts_inactive_not_found_service(tmp_path, monkeypatch):
    monkeypatch.setattr(planner, "ROOT", tmp_path)
    base = tmp_path / "benchmarks/results/resum/training_collection/base"
    base.mkdir(parents=True)
    (base / "server_config.json").write_text("{}")
    (base / "prepared_rollouts.json").write_text("[]")
    (base / "controller_status.json").write_text(json.dumps({
        "stage": "complete", "jobs": {str(i): {"stage": "complete"} for i in range(16)}}))
    (base / "controller_manifest.json").write_text(json.dumps({
        "sources": {"code_sha256": {
            "benchmarks/resum_training.py": planner.COLLECTION_TRAINER_SHA256,
            "benchmarks/resum_collect.py": planner.COLLECTION_COLLECTOR_SHA256},
            "model_checkpoint_sha256": "a" * 64},
        "server_config_sha256": planner.sha256(base / "server_config.json")}))
    calls = []

    def systemctl(args, **kwargs):
        calls.append(args)
        output = "inactive\n" if args[2] == "is-active" else "not-found\n"
        return subprocess.CompletedProcess(args, 3, stdout=output)

    monkeypatch.setattr(planner.subprocess, "run", systemctl)
    assert planner.validate_collection_released() == "a" * 64
    assert [args[2] for args in calls] == ["is-active", "is-enabled"]


def test_four_patch_stack_and_capture_helper_are_pinned(tmp_path):
    assert planner.TRAINER_SHA256 == "ea629c680636fd66dd5b99878cbedd1cab31a8f1048402f63b2e5e773c5fe9e9"
    assert "resum_train_step_parity_coverage_candidate.patch" in planner.PATCH_SHA256
    assert "resum_post_update_hf_capture_candidate.patch" in planner.PATCH_SHA256
    for name, expected in planner.PATCH_SHA256.items():
        assert planner.sha256(planner.ROOT / "benchmarks/patches" / name) == expected
    assert planner.sha256(planner.ROOT / "benchmarks/resum_adapter_parity.py") == planner.ADAPTER_PARITY_SHA256
    target = frozen_sources(tmp_path) / "resum_training.py"
    for name in ("resum_train_step_one_task_diagnostic_candidate.patch",
                 "resum_train_step_skip_zero_advantage_candidate.patch",
                 "resum_train_step_parity_coverage_candidate.patch",
                 "resum_post_update_hf_capture_candidate.patch"):
        subprocess.run(["patch", "-s", "-p1", "-d", str(tmp_path), "-i",
                        str(planner.ROOT / "benchmarks/patches" / name)], check=True)
    assert planner.sha256(target) == planner.TRAINER_SHA256


def test_fallback_stack_hashes_from_frozen_sources(tmp_path):
    for name, expected in planner.FALLBACK_PATCH_SHA256.items():
        assert planner.sha256(planner.ROOT / "benchmarks/patches" / name) == expected
    target = frozen_sources(tmp_path)
    for name in FALLBACK_PATCHES:
        subprocess.run(["patch", "-s", "--fuzz=0", "-p1", "-d", str(tmp_path), "-i",
                        str(planner.ROOT / "benchmarks/patches" / name)], check=True)
    assert planner.sha256(target / "resum_training.py") == planner.FALLBACK_COLLECTION_TRAINER_SHA256
    assert planner.sha256(target / "resum_collect.py") == planner.FALLBACK_COLLECTOR_SHA256
    subprocess.run(["patch", "-s", "--fuzz=0", "-p1", "-d", str(tmp_path), "-i",
                    str(planner.ROOT / "benchmarks/patches/resum_pre_update_parity_diagnostic_candidate.patch")],
                   check=True)
    assert planner.sha256(target / "resum_training.py") == planner.FALLBACK_TRAINER_SHA256


def test_fallback_requires_no_eligible_original_and_exact_completed_batch(tmp_path, monkeypatch):
    monkeypatch.setattr(planner, "ROOT", tmp_path)
    benchmarks = tmp_path / "benchmarks"
    benchmarks.mkdir()
    splits = {"training": [{"instance_id": "rich_4079", "task_number": 129}],
              "training_smoke": [{"instance_id": task} for task in
                                 ("rich_3067", "rich_3944", "fastapi_14360", "fastapi_15280")],
              "validation": []}
    (benchmarks / "resum_task_splits.json").write_text(json.dumps(splits))
    base_dir = benchmarks / "results/resum/training_collection/base"
    base_dir.mkdir(parents=True)
    tasks = ("rich_3067", "rich_3944", "fastapi_14360", "fastapi_15280")
    base_records = sum((records(rewards=(0, 0, 0, 0), compaction=False, task=task)
                        for task in tasks), [])
    (base_dir / "prepared_rollouts.json").write_text(json.dumps(base_records))
    (base_dir / "collection_manifest.json").write_text(json.dumps({
        "server_config_sha256": "s" * 64,
        "split_sha256": planner.sha256(benchmarks / "resum_task_splits.json")}))
    fallback_dir = benchmarks / "results/resum/training_collection_rich_4079/base-rich-4079"
    fallback_dir.mkdir(parents=True)
    prepared = fallback_dir / "prepared_rollouts.json"
    rich = records(task="rich_4079")
    prepared.write_text(json.dumps(rich))
    jobs = []
    for i, seed in enumerate((42, 43, 44, 45)):
        run_dir = fallback_dir / "rich_4079" / f"seed_{seed}"
        run_dir.mkdir(parents=True)
        (run_dir / "result.json").write_text(json.dumps({"status": "complete",
            "instance_id": "rich_4079", "rollout_id": rich[i]["rollout_id"],
            "verification": {"resolved": bool(rich[i]["reward"])}}))
        jobs.append({"task_id": "rich_4079", "task_number": 129,
                     "seed": seed, "run_dir": str(run_dir)})
    manifest = {"batch": "base-rich-4079", "model": "gemma-4-31b-it",
                "served_model_alias": "gemma-4-31b-it", "policy_checkpoint": None,
                "base_checkpoint_sha256": "a" * 64, "server_config_sha256": "s" * 64,
                "split_sha256": planner.sha256(benchmarks / "resum_task_splits.json"),
                "code_sha256": {"benchmarks/resum_collect.py": planner.FALLBACK_COLLECTOR_SHA256,
                                "benchmarks/resum_training.py": planner.FALLBACK_COLLECTION_TRAINER_SHA256},
                "jobs": jobs}
    manifest_path = fallback_dir / "collection_manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    planner.validate_fallback("a" * 64, prepared)
    (base_dir / "collection_manifest.json").write_text(json.dumps({
        "server_config_sha256": "s" * 64, "split_sha256": "wrong"}))
    with pytest.raises(ValueError, match="Frozen base split"):
        planner.validate_fallback("a" * 64, prepared)
    (base_dir / "collection_manifest.json").write_text(json.dumps({
        "server_config_sha256": "s" * 64,
        "split_sha256": planner.sha256(benchmarks / "resum_task_splits.json")}))
    with pytest.raises(ValueError, match="canonical prepared"):
        planner.validate_fallback("a" * 64, tmp_path / "copy.json")
    monkeypatch.setattr(planner.training, "require_base_checkpoint", lambda rows, base: "a" * 64)
    assert planner.validate_rollouts(prepared, tmp_path, fallback=True)["task_id"] == "rich_4079"
    base_records[:4] = records(task="rich_3067")
    (base_dir / "prepared_rollouts.json").write_text(json.dumps(base_records))
    with pytest.raises(ValueError, match="already has an eligible"):
        planner.validate_fallback("a" * 64, prepared)
    base_records[:4] = records(compaction=False)
    (base_dir / "prepared_rollouts.json").write_text(json.dumps(base_records))
    planner.validate_fallback("a" * 64, prepared)
    base_records[:4] = records(rewards=(0, 0, 0, 0), compaction=False)
    (base_dir / "prepared_rollouts.json").write_text(json.dumps(base_records))
    manifest["code_sha256"]["benchmarks/resum_training.py"] = "wrong"
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="exact BF16 base and source provenance"):
        planner.validate_fallback("a" * 64, prepared)
