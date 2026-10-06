"""CPU-only checks for the unapplied #61 launch planner patch."""

import importlib.util
import json
import subprocess
from pathlib import Path

import pytest

PATCHES = Path(__file__).parent
ROOT = PATCHES.parents[1]


@pytest.fixture
def planner(tmp_path):
    target = tmp_path / "benchmarks/patches"
    target.mkdir(parents=True)
    source = PATCHES / "resum_real_train_launch_plan.py"
    (target / source.name).write_bytes(source.read_bytes())
    subprocess.run(["patch", "-s", "--fuzz=0", "-p1", "-d", str(tmp_path), "-i",
                    str(PATCHES / "resum_real_train_launch_plan_fastapi_14349_candidate.patch")],
                   check=True)
    spec = importlib.util.spec_from_file_location("candidate_planner", target / source.name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.ROOT = ROOT
    return module


def records(task, rewards=(0, 1, 0, 1), compaction=True):
    return [{"task_id": task, "rollout_id": f"{task}-r{i}", "policy_version": "base",
             "policy_base": "gemma-4-31b-it", "policy_precision": "bf16",
             "policy_checkpoint": "frozen-revision", "base_checkpoint_sha256": "a" * 64,
             "reward": reward, "reward_source": "grader:real",
             "segments": [{"input_ids": [1, 2], "action_mask": [False, True],
                           "old_logprobs": [None, -0.5],
                           "resum_segment_index": int(compaction and i == 0)}]}
            for i, reward in enumerate(rewards)]


def set_grader_rewards(prepared, rewards):
    for i, seed in enumerate((42, 43, 44, 45)):
        result_path = prepared.parent / prepared.parent.name.removeprefix("base-").replace("-", "_") / f"seed_{seed}" / "result.json"
        result = json.loads(result_path.read_text())
        result["verification"]["resolved"] = bool(rewards[i])
        result_path.write_text(json.dumps(result))


def fixture_campaign(tmp_path, planner):
    planner.ROOT = tmp_path
    benchmarks = tmp_path / "benchmarks"
    benchmarks.mkdir(exist_ok=True)
    (benchmarks / "task_ids.json").write_text(json.dumps(["x"] * 60 + ["fastapi_14349"]))
    splits = {"training": [{"instance_id": "rich_4079", "task_number": 129},
                           {"instance_id": "fastapi_14349", "task_number": 61}],
              "training_smoke": [{"instance_id": task} for task in
                                 ("rich_3067", "rich_3944", "fastapi_14360", "fastapi_15280")],
              "validation": []}
    (benchmarks / "resum_task_splits.json").write_text(json.dumps(splits))
    base = benchmarks / "results/resum/training_collection/base"
    base.mkdir(parents=True)
    (base / "server_config.json").write_text("{}")
    server_digest = planner.sha256(base / "server_config.json")
    split_digest = planner.sha256(benchmarks / "resum_task_splits.json")
    (base / "collection_manifest.json").write_text(json.dumps({
        "server_config_sha256": server_digest, "split_sha256": split_digest}))
    original = sum((records(task, (0, 0, 0, 0), False) for task in
                    ("rich_3067", "rich_3944", "fastapi_14360", "fastapi_15280")), [])
    (base / "prepared_rollouts.json").write_text(json.dumps(original))

    def batch(task, number, collection, batch_name, rewards, trainer_hash, collector_hash):
        directory = benchmarks / "results/resum" / collection / batch_name
        directory.mkdir(parents=True)
        prepared = directory / "prepared_rollouts.json"
        rows = records(task, rewards)
        prepared.write_text(json.dumps(rows))
        jobs = []
        for i, seed in enumerate((42, 43, 44, 45)):
            run_dir = directory / task / f"seed_{seed}"
            run_dir.mkdir(parents=True)
            (run_dir / "result.json").write_text(json.dumps({
                "status": "complete", "instance_id": task, "rollout_id": rows[i]["rollout_id"],
                "verification": {"resolved": bool(rows[i]["reward"])}}))
            jobs.append({"task_id": task, "task_number": number, "seed": seed,
                         "run_dir": str(run_dir)})
        manifest = {"batch": batch_name, "model": "gemma-4-31b-it",
                    "served_model_alias": "gemma-4-31b-it", "policy_checkpoint": None,
                    "base_checkpoint_sha256": "a" * 64, "server_config_sha256": server_digest,
                    "split_sha256": split_digest,
                    "code_sha256": {"benchmarks/resum_collect.py": collector_hash,
                                    "benchmarks/resum_training.py": trainer_hash},
                    "jobs": jobs}
        (directory / "collection_manifest.json").write_text(json.dumps(manifest))
        return prepared, manifest

    rich, _ = batch("rich_4079", 129, "training_collection_rich_4079", "base-rich-4079",
                    (0, 0, 0, 0), planner.FALLBACK_TRAINER_SHA256,
                    planner.FALLBACK_COLLECTOR_SHA256)
    fastapi, manifest = batch("fastapi_14349", 61, "training_collection_fastapi_14349",
                              "base-fastapi-14349", (0, 1, 0, 1),
                              planner.SECOND_FALLBACK_TRAINER_SHA256,
                              planner.SECOND_FALLBACK_COLLECTOR_SHA256)
    return base, rich, fastapi, manifest


def test_source_patch_hashes_and_bounded_command(planner, tmp_path):
    assert planner.sha256(PATCHES / "resum_base_fastapi_14349_fallback_candidate.patch") == planner.SECOND_FALLBACK_PATCH_SHA256
    source_root = tmp_path / "source"
    target = source_root / "benchmarks"
    target.mkdir(parents=True)
    for name, expected in (("resum_collect.py", planner.FALLBACK_COLLECTOR_SHA256),
                           ("resum_training.py", planner.FALLBACK_TRAINER_SHA256)):
        source = ROOT / "benchmarks" / name
        assert planner.sha256(source) == expected
        (target / name).write_bytes(source.read_bytes())
    subprocess.run(["patch", "-s", "--fuzz=0", "-p1", "-d", str(source_root), "-i",
                    str(PATCHES / "resum_base_fastapi_14349_fallback_candidate.patch")], check=True)
    assert planner.sha256(target / "resum_collect.py") == planner.SECOND_FALLBACK_COLLECTOR_SHA256
    assert planner.sha256(target / "resum_training.py") == planner.SECOND_FALLBACK_TRAINER_SHA256
    argv = planner.command(tmp_path / "four.json", tmp_path / "base", tmp_path / "output")
    for value in ("--property=MemoryMax=224G", "--property=RuntimeMaxSec=86400",
                  "--nproc_per_node=3", "32", "--diagnostic-one-task-group",
                  "--skip-zero-advantage-segments", "--capture-post-update-hf"):
        assert value in argv


def test_second_fallback_requires_sequence_and_provenance(planner, tmp_path, monkeypatch):
    base, rich, fastapi, manifest = fixture_campaign(tmp_path, planner)
    monkeypatch.setattr(planner.training, "require_base_checkpoint", lambda rows, path: "a" * 64)
    planner.validate_second_fallback("a" * 64, fastapi)
    assert planner.validate_rollouts(fastapi, tmp_path, second_fallback=True)["task_id"] == "fastapi_14349"
    with pytest.raises(ValueError, match="canonical prepared"):
        planner.validate_second_fallback("a" * 64, tmp_path / "copy.json")
    rich.write_text(json.dumps(records("rich_4079")))
    set_grader_rewards(rich, (0, 1, 0, 1))
    with pytest.raises(ValueError, match="homogeneous"):
        planner.validate_second_fallback("a" * 64, fastapi)
    rich.write_text(json.dumps(records("rich_4079", (0, 0, 0, 0))))
    set_grader_rewards(rich, (0, 0, 0, 0))
    rich_jobs = json.loads((rich.parent / "collection_manifest.json").read_text())["jobs"]
    Path(rich_jobs[0]["run_dir"]).joinpath("result.json").write_text(json.dumps({"status": "failed"}))
    with pytest.raises(ValueError, match="completed real grader"):
        planner.validate_second_fallback("a" * 64, fastapi)
    Path(rich_jobs[0]["run_dir"]).joinpath("result.json").write_text(json.dumps({
        "status": "complete", "instance_id": "rich_4079", "rollout_id": "rich_4079-r0",
        "verification": {"resolved": False}}))
    fastapi.write_text(json.dumps(records("fastapi_14349", (0, 0, 0, 0))))
    set_grader_rewards(fastapi, (0, 0, 0, 0))
    with pytest.raises(ValueError, match="mixed real rewards"):
        planner.validate_second_fallback("a" * 64, fastapi)
    fastapi.write_text(json.dumps(records("fastapi_14349", compaction=False)))
    set_grader_rewards(fastapi, (0, 1, 0, 1))
    with pytest.raises(ValueError, match="accepted compaction"):
        planner.validate_second_fallback("a" * 64, fastapi)
    fastapi.write_text(json.dumps(records("fastapi_14349")))
    manifest["code_sha256"]["benchmarks/resum_training.py"] = "wrong"
    (fastapi.parent / "collection_manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="source provenance"):
        planner.validate_second_fallback("a" * 64, fastapi)


def test_second_fallback_rejects_wrong_split_and_server(planner, tmp_path):
    base, _, fastapi, manifest = fixture_campaign(tmp_path, planner)
    task_ids = tmp_path / "benchmarks/task_ids.json"
    task_ids.write_text(json.dumps(["x"] * 61))
    with pytest.raises(ValueError, match="distinct frozen"):
        planner.validate_second_fallback("a" * 64, fastapi)
    task_ids.write_text(json.dumps(["x"] * 60 + ["fastapi_14349"]))
    (base / "server_config.json").write_text('{"changed": true}')
    with pytest.raises(ValueError, match="server config"):
        planner.validate_second_fallback("a" * 64, fastapi)


def test_second_fallback_rejects_eligible_original_and_wrong_seed(planner, tmp_path):
    base, _, fastapi, manifest = fixture_campaign(tmp_path, planner)
    original = json.loads((base / "prepared_rollouts.json").read_text())
    original[:4] = records("rich_3067")
    (base / "prepared_rollouts.json").write_text(json.dumps(original))
    with pytest.raises(ValueError, match="already has an eligible"):
        planner.validate_second_fallback("a" * 64, fastapi)
    original[:4] = records("rich_3067", (0, 0, 0, 0), False)
    (base / "prepared_rollouts.json").write_text(json.dumps(original))
    manifest["jobs"][0]["seed"] = 46
    (fastapi.parent / "collection_manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="exactly four seed jobs"):
        planner.validate_second_fallback("a" * 64, fastapi)
