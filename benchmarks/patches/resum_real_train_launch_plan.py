"""CPU-only preflight and command printer for one REAL base-policy train diagnostic.

This file has no execution switch. Review its printed command before launching it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks"))
import resum_training as training  # noqa: E402 -- production input validator

TRAINER_SHA256 = "ea629c680636fd66dd5b99878cbedd1cab31a8f1048402f63b2e5e773c5fe9e9"
FALLBACK_TRAINER_SHA256 = "78976dbf9ac51c16f71831a4a7316a931b86336f494be425a1e380e69160487e"
FALLBACK_COLLECTION_TRAINER_SHA256 = "713db91af3091e278d29a1e49cbbacfea8d8699e189e97ad1d548561295521ad"
FALLBACK_COLLECTOR_SHA256 = "071e5b95f146b2e06bc12b59ddaa1654ad385496b3b145bc440c4ae11ee18178"
COLLECTION_COLLECTOR_SHA256 = "5ca18384e46b51264ddb8a7afee253fb940b80033658642add3799b0df04ba7d"
FALLBACK_PATCH_SHA256 = {
    "resum_base_rich_4079_collect_candidate.patch": "74e94631e656018e683a38da602ae0c6befe3df69bf8d6e54451d60f6503a7e5",
    "resum_train_step_rich_4079_stacked_candidate.patch": "82b7e78267cd8661700d209cdf2e9f93ee61dafea0d3503241ad8613984f8014",
}
PATCH_SHA256 = {
    "resum_train_step_one_task_diagnostic_candidate.patch": "96f1787bbb6f9fa060f14f61e1f2768c87d65c20cfec0db0602c2159dc2fe088",
    "resum_train_step_skip_zero_advantage_candidate.patch": "49921f3b1af824a25cfef02ce527937afa4144746b7309a69ff5e014ca771815",
    "resum_train_step_parity_coverage_candidate.patch": "eab731e3e05159fe4d6ad841bd527116d0caf4af46d38d86df512ff8d2c92a34",
    "resum_post_update_hf_capture_candidate.patch": "9e1cdea47d8b666760b3e3844887dcb20b34eff4b8e21f5b9022f0ef218b4b55",
    "resum_train_step_3x5090_candidate.patch": "1d238c99a9521d7063a598d64123d9ff9f903e1bc81769a8f2bba558335265e2",
}
HELPER_SHA256 = "711f39edb7a0e8dcce4e932a65f6f27582eb4f72b68c0598b9d9e7d0cbd6b66e"
ADAPTER_PARITY_SHA256 = "475afd0b74f5fb458f99d8bc7f4a9bbf54f39efb774dd6b4178a255d2fa738d5"
COLLECTION_TRAINER_SHA256 = "b19f10d4da1818cac906b89b5da9df3cac9cc8c5e77c07762f7f85a7179b05bd"
GPUS = {0, 1, 5}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_sources(*, fallback: bool = False) -> dict[str, str]:
    paths = {"trainer": (ROOT / "benchmarks/resum_training.py",
                          FALLBACK_TRAINER_SHA256 if fallback else TRAINER_SHA256),
             "lora_helper": (ROOT / "benchmarks/patches/resum_lora_chunk_candidate.py", HELPER_SHA256),
             "adapter_parity": (ROOT / "benchmarks/resum_adapter_parity.py", ADAPTER_PARITY_SHA256)}
    if fallback:
        paths["collector"] = (ROOT / "benchmarks/resum_collect.py", FALLBACK_COLLECTOR_SHA256)
    paths.update({name: (ROOT / "benchmarks/patches" / name, expected)
                  for name, expected in PATCH_SHA256.items()})
    if fallback:
        paths.update({name: (ROOT / "benchmarks/patches" / name, expected)
                      for name, expected in FALLBACK_PATCH_SHA256.items()})
    actual = {}
    for name, (path, expected) in paths.items():
        digest = sha256(path)
        if digest != expected:
            raise ValueError(f"{name} SHA256 differs: {digest}; expected {expected}")
        actual[name] = digest
    return actual


def validate_collection_released() -> str:
    base = ROOT / "benchmarks/results/resum/training_collection/base"
    status = json.loads((base / "controller_status.json").read_text())
    manifest = json.loads((base / "controller_manifest.json").read_text())
    if status.get("stage") != "complete" or len(status.get("jobs", {})) != 16 or any(
        job.get("stage") != "complete" for job in status["jobs"].values()
    ):
        raise ValueError("The frozen 16-rollout BF16 campaign is not complete")
    if not (base / "prepared_rollouts.json").is_file():
        raise ValueError("Completed campaign lacks prepared_rollouts.json")
    frozen = manifest.get("sources", {})
    if frozen.get("code_sha256", {}).get("benchmarks/resum_training.py") != COLLECTION_TRAINER_SHA256:
        raise ValueError("Collection manifest does not preserve the expected frozen trainer")
    if frozen.get("code_sha256", {}).get("benchmarks/resum_collect.py") != COLLECTION_COLLECTOR_SHA256:
        raise ValueError("Collection manifest does not preserve the expected frozen collector")
    collection_digest = frozen.get("model_checkpoint_sha256")
    if not isinstance(collection_digest, str) or not re.fullmatch(r"[0-9a-f]{64}", collection_digest):
        raise ValueError("Collection manifest lacks BF16 checkpoint digest")
    if manifest.get("server_config_sha256") != sha256(base / "server_config.json"):
        raise ValueError("Collection BF16 server config changed")
    service = "gemma-swe-resum-base-rollouts.service"
    active = subprocess.run(["systemctl", "--user", "is-active", service],
                            capture_output=True, text=True, timeout=10).stdout.strip()
    enabled = subprocess.run(["systemctl", "--user", "is-enabled", service],
                             capture_output=True, text=True, timeout=10).stdout.strip()
    if active != "inactive" or enabled not in {"disabled", "not-found"}:
        raise ValueError(f"Collection service must be stopped and disabled after completion "
                         f"(active={active!r}, enabled={enabled!r})")
    return collection_digest


def eligible_group(rollouts: list[training.Rollout]) -> bool:
    return (len({r.reward for r in rollouts}) > 1
            and any(s.resum_segment_index > 0 for r in rollouts for s in r.segments))


def validate_fallback(base_digest: str, path: Path) -> None:
    splits = json.loads((ROOT / "benchmarks/resum_task_splits.json").read_text())
    extension = [x for x in splits["training"]
                 if x["instance_id"] == "rich_4079" and x["task_number"] == 129]
    if len(extension) != 1 or any(x["instance_id"] == "rich_4079"
                                  for x in splits["training_smoke"] + splits["validation"]):
        raise ValueError("#129 rich_4079 is not the distinct predeclared training fallback")
    base_path = ROOT / "benchmarks/results/resum/training_collection/base/prepared_rollouts.json"
    base_rollouts = training.load_rollouts(base_path, expected_group_size=4,
                                           expected_policy_version="base")
    if len(base_rollouts) != 16 or len({r.task_id for r in base_rollouts}) != 4:
        raise ValueError("Frozen base prepared JSON must contain all 16 rollouts")
    if any(r.base_checkpoint_sha256 != base_digest for r in base_rollouts):
        raise ValueError("Frozen base prepared JSON has a different BF16 checkpoint")
    groups = {}
    for rollout in base_rollouts:
        groups.setdefault(rollout.task_id, []).append(rollout)
    if any(eligible_group(group) for group in groups.values()):
        raise ValueError("Original base batch already has an eligible diagnostic group")
    fallback_dir = ROOT / "benchmarks/results/resum/training_collection_rich_4079/base-rich-4079"
    if path != (fallback_dir / "prepared_rollouts.json").resolve():
        raise ValueError("Fallback input must be the canonical prepared rich_4079 JSON")
    manifest = json.loads((fallback_dir / "collection_manifest.json").read_text())
    original = json.loads((ROOT / "benchmarks/results/resum/training_collection/base/collection_manifest.json").read_text())
    split_digest = sha256(ROOT / "benchmarks/resum_task_splits.json")
    if original.get("split_sha256") != split_digest:
        raise ValueError("Frozen base split differs from the current fallback task selection")
    if (manifest.get("batch") != "base-rich-4079" or manifest.get("model") != "gemma-4-31b-it"
            or manifest.get("served_model_alias") != "gemma-4-31b-it"
            or manifest.get("policy_checkpoint") is not None
            or manifest.get("base_checkpoint_sha256") != base_digest
            or manifest.get("server_config_sha256") != original.get("server_config_sha256")
            or manifest.get("split_sha256") != split_digest
            or manifest.get("code_sha256", {}).get("benchmarks/resum_collect.py") != FALLBACK_COLLECTOR_SHA256
            or manifest.get("code_sha256", {}).get("benchmarks/resum_training.py") != FALLBACK_COLLECTION_TRAINER_SHA256):
        raise ValueError("Fallback collection manifest lacks exact BF16 base and source provenance")
    jobs = manifest.get("jobs", [])
    if {(j.get("task_id"), j.get("task_number"), j.get("seed")) for j in jobs} != {
        ("rich_4079", 129, seed) for seed in (42, 43, 44, 45)
    } or len(jobs) != 4:
        raise ValueError("Fallback collection must contain exactly four #129 seed jobs")
    prepared = training.load_rollouts(path, expected_group_size=4,
                                      expected_policy_version="base")
    by_id = {r.rollout_id: r for r in prepared}
    if len(prepared) != 4 or {r.task_id for r in prepared} != {"rich_4079"}:
        raise ValueError("Fallback prepared JSON must have four #129 rollouts")
    seen_rollouts = set()
    for job in jobs:
        run_dir = (fallback_dir / "rich_4079" / f"seed_{job['seed']}").resolve()
        if Path(job["run_dir"]).resolve() != run_dir:
            raise ValueError("Fallback job path differs from isolated batch directory")
        result = json.loads((run_dir / "result.json").read_text())
        if result.get("status") != "complete" or not isinstance(
            result.get("verification", {}).get("resolved"), bool
        ):
            raise ValueError("Fallback job lacks a completed real grader result")
        rollout = by_id.get(result.get("rollout_id"))
        if (rollout is None or result.get("instance_id") != "rich_4079"
                or rollout.reward != float(result["verification"]["resolved"])):
            raise ValueError("Fallback prepared rollout differs from its grader result")
        seen_rollouts.add(rollout.rollout_id)
    if seen_rollouts != set(by_id):
        raise ValueError("Fallback prepared rollouts do not match four grader results")


def validate_rollouts(path: Path, base: Path, *, fallback: bool = False) -> dict[str, object]:
    rollouts = training.load_rollouts(path, expected_group_size=4,
                                      expected_policy_version="base")
    if len(rollouts) != 4 or len({r.task_id for r in rollouts}) != 1:
        raise ValueError("Diagnostic JSON must hold four original rollouts from one task")
    allowed = {x["instance_id"] for x in json.loads(
        (ROOT / "benchmarks/resum_task_splits.json").read_text())["training_smoke"]}
    if fallback:
        allowed.add("rich_4079")
    if rollouts[0].task_id not in allowed or (fallback and rollouts[0].task_id != "rich_4079"):
        raise ValueError("Task is outside frozen training_smoke split")
    if not eligible_group(rollouts):
        raise ValueError("Task needs mixed real rewards and exercised compaction")
    compactions = sum(max(s.resum_segment_index for s in r.segments) for r in rollouts)
    if compactions < 1:
        raise ValueError("Diagnostic must exercise at least one compaction")
    if any(len(s.input_ids) > 32768 for r in rollouts for s in r.segments):
        raise ValueError("A segment exceeds the guarded 32768-token limit")
    digest = training.require_base_checkpoint(rollouts, base)
    return {"task_id": rollouts[0].task_id, "rollouts": 4,
            "segments": sum(len(r.segments) for r in rollouts),
            "compactions": compactions, "rewards": [r.reward for r in rollouts],
            "base_checkpoint_sha256": digest,
            "policy_checkpoint": rollouts[0].policy_checkpoint,
            "rollouts_sha256": sha256(path)}


def parse_gpu_table(output: str) -> dict[int, tuple[str, str, int]]:
    result = {}
    for line in output.splitlines():
        index, uuid, name, free = [x.strip() for x in line.split(",", 3)]
        result[int(index)] = (uuid, name, int(free.split()[0]))
    return result


def validate_host_and_gpus() -> None:
    if training.host_available_gib() < 160:
        raise ValueError("Host MemAvailable is below 160 GiB preflight reserve")
    output = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,name,memory.free", "--format=csv,noheader,nounits"],
        text=True, timeout=10)
    table = parse_gpu_table(output)
    if not GPUS <= table.keys():
        raise ValueError("Physical GPUs 0,1,5 are missing")
    for index in GPUS:
        _, name, free_mib = table[index]
        if "5090" not in name or free_mib < 28000:
            raise ValueError(f"GPU {index} is not a free RTX 5090: {name}, {free_mib} MiB free")
    apps = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name", "--format=csv,noheader"],
        text=True, timeout=10)
    selected_uuids = {table[index][0] for index in GPUS}
    for line in apps.splitlines():
        if line.split(",", 1)[0].strip() in selected_uuids:
            raise ValueError("Compute process remains on a selected 5090; BF16 serving must be stopped")


def command(rollouts: Path, base: Path, output: Path) -> list[str]:
    if output.exists():
        raise ValueError("Output path already exists")
    if not output.parent.is_dir():
        raise ValueError("Output parent must already exist")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", output.name):
        raise ValueError("Output basename must be a simple unique identifier")
    unit = "resum-real-diag-" + output.name.replace("_", "-")
    return ["systemd-run", "--user", "--collect", "--wait", f"--unit={unit}",
            "--property=MemoryMax=224G", "--property=MemorySwapMax=0",
            "--property=RuntimeMaxSec=86400", f"--working-directory={ROOT}",
            "--setenv=RESUM_ENABLE_GPU=1", "--setenv=CUDA_VISIBLE_DEVICES=0,1,5",
            "--setenv=CUDA_DEVICE_ORDER=PCI_BUS_ID", "--setenv=NCCL_P2P_DISABLE=1",
            "--setenv=PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
            "--setenv=HF_HUB_OFFLINE=1",
            str(ROOT / "benchmarks/.venv/bin/torchrun"), "--standalone", "--nnodes=1",
            "--nproc_per_node=3", str(ROOT / "benchmarks/resum_training.py"), "train-step",
            "--base", str(base), "--rank", "32", "--alpha", "64", "--chunk-size", "128",
            "--rollouts", str(rollouts), "--policy-version", "base",
            "--next-policy-version", "diagnostic-only", "--diagnostic-one-task-group",
            "--skip-zero-advantage-segments", "--three-5090-rank-train-step",
            "--fsdp-cpu-offload-first-layers", "60", "--chunked-lora-delta",
            "--lora-delta-chunk-size", "1024", "--unpinned-cpu-offload",
            "--trim-cache-before-backward", "--attention-backend", "flex_attention",
            "--capture-post-update-hf",
            "--min-host-available-gib", "32", "--min-gpu-headroom-gib", "1",
            "--output", str(output)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollouts", type=Path, required=True,
                        help="Prepared JSON containing exactly four real base-policy rollouts")
    parser.add_argument("--base", type=Path, default=ROOT / "models/gemma-4-31b-it")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fallback-rich-4079", action="store_true",
                        help="Use completed isolated #129 collection only if the original 16 lack an eligible group")
    args = parser.parse_args()
    rollouts, base, output = (p.resolve() for p in (args.rollouts, args.base, args.output))
    if not (ROOT / "benchmarks/.venv/bin/torchrun").is_file():
        raise ValueError("Pinned torchrun is missing")
    collection_digest = validate_collection_released()
    sources = validate_sources(fallback=args.fallback_rich_4079)
    if args.fallback_rich_4079:
        validate_fallback(collection_digest, rollouts)
    evidence = validate_rollouts(rollouts, base, fallback=args.fallback_rich_4079)
    if evidence["base_checkpoint_sha256"] != collection_digest:
        raise ValueError("Diagnostic rollouts do not use the frozen campaign BF16 checkpoint")
    validate_host_and_gpus()
    argv = command(rollouts, base, output)
    print(json.dumps({"diagnostic_only": True, "source_sha256": sources,
                      "input": evidence, "memory_max_gib": 224,
                      "runtime_max_seconds": 86400}, indent=2))
    print("REVIEW ONLY; command not executed:\n" + shlex.join(argv))


if __name__ == "__main__":
    main()
