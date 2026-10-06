"""CPU-only plan and audit for paired, held-out BF16 ReSum validation.

This candidate never starts a server or an episode. Save ``plan`` stdout as a
manifest, review it, run its argv lists externally, then invoke ``audit``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
MODEL = "gemma-4-31b-it"
SOURCES = (
    "benchmarks/run_one.py", "benchmarks/resum_context.py",
    "benchmarks/serve_model.py", "benchmarks/resum_training.py",
    "benchmarks/patches/resum_bf16_validation_candidate.py",
)
SEEDS = (46, 47)  # Fresh relative to training collection's 42--45.


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def base_digest(base: Path) -> str:
    index_path = base / "model.safetensors.index.json"
    shards = sorted(set(json.loads(index_path.read_text())["weight_map"].values()))
    total = hashlib.sha256()
    for path in [base / "config.json", index_path, *(base / name for name in shards)]:
        total.update(path.name.encode())
        total.update(bytes.fromhex(digest(path)))
    return total.hexdigest()


def common_server_argv(argv: list[str]) -> list[str]:
    common = []
    skip = {"--port", "--max-lora-rank", "--lora-modules"}
    i = 0
    while i < len(argv):
        if argv[i] == "--enable-lora":
            i += 1
        elif argv[i] in skip:
            i += 2
        else:
            common.append(argv[i])
            i += 1
    return common


def server_identity(path: Path, *, adapter_alias: str | None) -> dict:
    config = json.loads(path.read_text())
    argv = config["argv"]
    if Path(config["model_path"]).resolve() != (ROOT / "models" / MODEL).resolve():
        raise ValueError("Server does not use the same local BF16 base")
    if argv[argv.index("--served-model-name") + 1] != MODEL:
        raise ValueError("Wrong served base name")
    if int(argv[argv.index("--max-model-len") + 1]) != 32768:
        raise ValueError("Validation requires actual 32768-token serving")
    if ("--enable-lora" in argv) != ("--lora-modules" in argv):
        raise ValueError("Incomplete LoRA serving flags")
    has_lora = "--enable-lora" in argv
    if has_lora != (adapter_alias is not None):
        raise ValueError("Adapter presence differs from requested arm")
    if adapter_alias:
        if int(argv[argv.index("--max-lora-rank") + 1]) < 32:
            raise ValueError("Adapter server does not permit rank 32")
        modules = argv[argv.index("--lora-modules") + 1:]
        if len(modules) != 1 or not modules[0].startswith(adapter_alias + "="):
            raise ValueError("Expected exactly the requested adapter alias")
    return config


def plan(output_root: Path, base_config: Path, adapter_config: Path,
         adapter_dir: Path, adapter_alias: str, checkpoint_id: str,
         base_checkpoint_sha256: str, base_url: str, adapter_url: str) -> dict:
    if not all(re.fullmatch(r"[0-9a-f]{64}", value)
               for value in (checkpoint_id, base_checkpoint_sha256)):
        raise ValueError("Expected lowercase SHA-256 checkpoint digests")
    if adapter_alias == MODEL:
        raise ValueError("Adapter alias must differ from BF16 base alias")
    base = server_identity(base_config, adapter_alias=None)
    updated = server_identity(adapter_config, adapter_alias=adapter_alias)
    if (base["vllm_version"] != updated["vllm_version"]
            or common_server_argv(base["argv"]) != common_server_argv(updated["argv"])):
        raise ValueError("Server software or common inference flags differ across arms")
    if base_digest(ROOT / "models" / MODEL) != base_checkpoint_sha256:
        raise ValueError("Local BF16 checkpoint bytes differ from requested digest")
    modules = updated["argv"][updated["argv"].index("--lora-modules") + 1]
    if Path(modules.split("=", 1)[1]).resolve() != adapter_dir.resolve():
        raise ValueError("Server adapter path differs from the requested adapter")
    state = json.loads((adapter_dir / "training_state.json").read_text())
    adapter = json.loads((adapter_dir / "adapter_config.json").read_text())
    adapter_manifest = json.loads((adapter_dir / "adapter_manifest.json").read_text())
    if (state.get("adapter_sha256") != checkpoint_id
            or adapter_manifest.get("tensor_sha256") != checkpoint_id
            or (state.get("rank"), state.get("alpha")) != (32, 64)
            or (adapter.get("r"), adapter.get("lora_alpha")) != (32, 64)
            or digest(adapter_dir / "adapter_model.safetensors")
            != adapter_manifest.get("safetensors_file_sha256")):
        raise ValueError("Adapter identity, rank, or file hash differs")
    if state.get("base_checkpoint_sha256") != base_checkpoint_sha256:
        raise ValueError("Trained adapter base checkpoint differs")
    split_path = ROOT / "benchmarks/resum_task_splits.json"
    index_path = ROOT / "benchmarks/task_ids.json"
    splits = json.loads(split_path.read_text())
    index = json.loads(index_path.read_text())
    if digest(index_path) != splits["task_index_sha256"]:
        raise ValueError("Canonical task index changed since split creation")
    tasks = splits["validation"]
    if len(tasks) != 12 or len({t["instance_id"] for t in tasks}) != 12:
        raise ValueError("Expected 12 unique reserved validation tasks")
    train = {t["instance_id"] for t in splits["training"]}
    excluded = set(splits["excluded_development_ids"])
    if any(t["instance_id"] in train | excluded
           or index[t["task_number"] - 1] != t["instance_id"] for t in tasks):
        raise ValueError("Heldout split overlaps development/training or task index differs")
    jobs = []
    for task in tasks:
        for seed in SEEDS:
            for arm, url, config in (("base", base_url, base_config),
                                     ("adapter", adapter_url, adapter_config)):
                run_dir = output_root / arm / task["instance_id"] / f"seed_{seed}"
                argv = [str(ROOT / "benchmarks/agent-env/bin/python"),
                        str(ROOT / "benchmarks/run_one.py"),
                        "--model", MODEL, "--harness", "mini-swe-agent",
                        "--instance", task["instance_id"], "--base-url", url,
                        "--output-dir", str(run_dir), "--server-config", str(config),
                        "--context", "32768", "--history-mode", "summary",
                        "--max-output-tokens", "8192", "--temperature", "1",
                        "--top-p", "1", "--seed", str(seed), "--max-steps", "60",
                        "--tool-timeout-seconds", "300", "--capture-training-data"]
                if arm == "adapter":
                    argv += ["--served-model-alias", adapter_alias,
                             "--summary-model-alias", MODEL,
                             "--policy-version", "validation-adapter",
                             "--policy-checkpoint", checkpoint_id]
                jobs.append({"arm": arm, "task_number": task["task_number"],
                             "instance_id": task["instance_id"], "seed": seed,
                             "run_dir": str(run_dir), "argv": argv})
    return {"schema_version": 1, "split_sha256": digest(split_path),
            "task_index_sha256": digest(index_path),
            "source_sha256": {name: digest(ROOT / name) for name in SOURCES},
            "base_checkpoint_sha256": base_checkpoint_sha256,
            "adapter_checkpoint_id": checkpoint_id, "adapter_alias": adapter_alias,
            "server_config_sha256": {"base": digest(base_config),
                                      "adapter": digest(adapter_config)},
            "jobs": jobs}


def audit(manifest: dict) -> dict:
    if digest(ROOT / "benchmarks/resum_task_splits.json") != manifest["split_sha256"]:
        raise ValueError("Heldout split changed")
    if digest(ROOT / "benchmarks/task_ids.json") != manifest["task_index_sha256"]:
        raise ValueError("Task index changed")
    for name, expected in manifest["source_sha256"].items():
        if digest(ROOT / name) != expected:
            raise ValueError(f"Source changed: {name}")
    paired: dict[tuple[int, int], dict[str, dict]] = {}
    grader: tuple[str, str] | None = None
    revision: str | None = None
    for job in manifest["jobs"]:
        run_dir = Path(job["run_dir"])
        result = json.loads((run_dir / "result.json").read_text())
        arm = job["arm"]
        expected = {"status": "complete", "instance_id": job["instance_id"],
                    "model": MODEL, "harness": "mini-swe-agent",
                    "context_window": 32768, "history_mode": "summary",
                    "max_output_tokens_per_call": 8192, "max_steps": 60,
                    "tool_timeout_seconds": 300, "capture_training_data": True,
                    "server_config_sha256": manifest["server_config_sha256"][arm]}
        for key, value in expected.items():
            if result.get(key) != value:
                raise ValueError(f"{run_dir}: wrong {key}")
        if digest(run_dir / "server_config.json") != expected["server_config_sha256"]:
            raise ValueError(f"{run_dir}: server snapshot changed")
        if result.get("sampling") != {"temperature": 1.0, "top_p": 1.0,
                                      "seed": job["seed"]}:
            raise ValueError(f"{run_dir}: wrong sampling")
        if result.get("compaction_threshold") != 24576 or result.get("summary_max_tokens") != 2048:
            raise ValueError(f"{run_dir}: wrong summary budget")
        if result.get("policy_base") != MODEL or result.get("model_revision") in (None, "unknown"):
            raise ValueError(f"{run_dir}: unknown base revision")
        if revision is None:
            revision = result["model_revision"]
        elif result["model_revision"] != revision:
            raise ValueError(f"{run_dir}: BF16 base revision differs")
        alias = manifest["adapter_alias"] if arm == "adapter" else MODEL
        checkpoint = manifest["adapter_checkpoint_id"] if arm == "adapter" else revision
        version = "validation-adapter" if arm == "adapter" else "base"
        if (result.get("served_model_alias") != alias
                or result.get("policy_version") != version
                or result.get("policy_checkpoint") != checkpoint
                or result.get("summary_model_alias") != MODEL):
            raise ValueError(f"{run_dir}: policy or summary alias differs")
        reward = (result.get("verification") or {}).get("resolved")
        if not isinstance(reward, bool):
            raise ValueError(f"{run_dir}: missing grader outcome")
        this_grader = (result.get("grader_version"), result.get("grader_image_id"))
        if not all(this_grader) or (grader is not None and this_grader != grader):
            raise ValueError(f"{run_dir}: grader provenance differs")
        grader = this_grader
        calls = [json.loads(line) for line in (run_dir / "training_calls.jsonl").read_text().splitlines()
                 if line.strip()]
        if not calls or len(calls) != result.get("model_calls"):
            raise ValueError(f"{run_dir}: incomplete call capture")
        if not (run_dir / "context_requests.jsonl").is_file():
            raise ValueError(f"{run_dir}: missing context requests")
        if any(not call.get("training_eligible")
               or call.get("policy_precision") != "bf16" or call.get("policy_base") != MODEL
               or call.get("served_model") != alias or call.get("policy_version") != version
               or call.get("checkpoint_id") != checkpoint for call in calls):
            raise ValueError(f"{run_dir}: call provenance differs")
        usage = result.get("usage")
        context = result.get("context_management")
        if not isinstance(usage, dict) or not isinstance(context, dict):
            raise ValueError(f"{run_dir}: missing usage or context management")
        if usage.get("llm_calls_with_usage") != result["model_calls"]:
            raise ValueError(f"{run_dir}: incomplete agent token usage")
        metrics = {"resolved": reward}
        for key, source in (("summary_count", context),
                            ("agent_prompt_tokens", usage),
                            ("agent_completion_tokens", usage),
                            ("summary_input_tokens", context),
                            ("summary_output_tokens", context)):
            source_key = key.removeprefix("agent_")
            value = source.get(source_key)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{run_dir}: invalid {key}")
            metrics[key] = value
        elapsed = result.get("elapsed_seconds")
        if (isinstance(elapsed, bool) or not isinstance(elapsed, (int, float))
                or not math.isfinite(elapsed) or elapsed < 0):
            raise ValueError(f"{run_dir}: invalid elapsed_seconds")
        metrics["wall_seconds"] = elapsed
        events_path = run_dir / "context_events.jsonl"
        events = [json.loads(line) for line in events_path.read_text().splitlines() if line.strip()] \
            if events_path.is_file() else []
        if sum(event.get("event") == "compaction" for event in events) != metrics["summary_count"]:
            raise ValueError(f"{run_dir}: summary count differs from compaction events")
        key = (job["task_number"], job["seed"])
        pair = paired.setdefault(key, {})
        if arm in pair:
            raise ValueError(f"{run_dir}: duplicate paired arm")
        pair[arm] = metrics | {"instance_id": job["instance_id"]}
    if len(paired) != 24 or any(set(pair) != {"base", "adapter"} for pair in paired.values()):
        raise ValueError("Expected 24 complete paired outcomes")
    counts = {"base": 0, "adapter": 0, "adapter_only": 0, "base_only": 0}
    rows = []
    strata = {name: {"pairs": 0, "counts": counts.copy(), "tasks": []}
              for name in ("both_compacted", "neither_compacted", "mixed_compaction")}
    for (number, seed), pair in sorted(paired.items()):
        if pair["base"]["instance_id"] != pair["adapter"]["instance_id"]:
            raise ValueError(f"#{number} seed {seed}: paired task IDs differ")
        if pair["base"]["summary_count"] and pair["adapter"]["summary_count"]:
            stratum = "both_compacted"
        elif not pair["base"]["summary_count"] and not pair["adapter"]["summary_count"]:
            stratum = "neither_compacted"
        else:
            stratum = "mixed_compaction"
        row = {"task_number": number, "instance_id": pair["base"]["instance_id"],
               "seed": seed, "compaction_stratum": stratum,
               "base": {k: v for k, v in pair["base"].items() if k != "instance_id"},
               "adapter": {k: v for k, v in pair["adapter"].items() if k != "instance_id"}}
        rows.append(row)
        for tally in (counts, strata[stratum]["counts"]):
            tally["base"] += pair["base"]["resolved"]
            tally["adapter"] += pair["adapter"]["resolved"]
            tally["adapter_only"] += (pair["adapter"]["resolved"]
                                      and not pair["base"]["resolved"])
            tally["base_only"] += (pair["base"]["resolved"]
                                   and not pair["adapter"]["resolved"])
        strata[stratum]["pairs"] += 1
        task = {"task_number": number, "instance_id": row["instance_id"]}
        if task not in strata[stratum]["tasks"]:
            strata[stratum]["tasks"].append(task)
    return {"paired_task_seeds": 24, "counts": counts,
            "absolute_rate_difference": (counts["adapter"] - counts["base"]) / 24,
            "pairs": rows, "compaction_strata": strata,
            "grader_version": grader[0], "grader_image_id": grader[1],
            "base_model_revision": revision}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("plan")
    for name in ("output-root", "base-config", "adapter-config", "adapter-dir",
                 "adapter-alias", "checkpoint-id", "base-checkpoint-sha256",
                 "base-url", "adapter-url"):
        p.add_argument("--" + name, required=True)
    a = sub.add_parser("audit")
    a.add_argument("manifest", type=Path)
    args = parser.parse_args()
    if args.command == "plan":
        value = plan(Path(args.output_root), Path(args.base_config),
                     Path(args.adapter_config), Path(args.adapter_dir),
                     args.adapter_alias, args.checkpoint_id,
                     args.base_checkpoint_sha256, args.base_url, args.adapter_url)
    else:
        value = audit(json.loads(args.manifest.read_text()))
    print(json.dumps(value, indent=2))


if __name__ == "__main__":
    main()
