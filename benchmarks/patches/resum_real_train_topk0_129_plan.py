"""CPU-only preflight and command printer for the fresh top_k=0 #129 batch.

This script never launches training. Run it after all four jobs and preparation finish.
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks/patches"))
import resum_real_train_launch_plan as prior  # noqa: E402

BATCH = ROOT / "benchmarks/results/resum/training_collection_rich_4079_topk0_v1/base-rich-4079"
TRAINER_SHA256 = "09a7985c4034309116c53cead0fef7378fa3d4500ba41422133e5d4bf7de4fb7"
CHECKPOINT_SHA256 = "a0d0af1b10ed2f006832e77e0541261f0844c1e738e0c07f5e59ae1c2762fc08"
SERVER_CONFIG_SHA256 = "d3949fea3dabe7e79d4c796a8dbbde279803a0bf636ad2e59c9f69f67b040dfe"
SPLIT_SHA256 = "6c63c398ece773ae91372f5ad11b343b94ad7fc7f5061d1e049fbd6a5cceece8"
PARENT_SERVER_CONFIG_SHA256 = "72f824317f6d0b0af775640b86c93846e23b3ceefebe31e46586bb84696bce7d"
PARENT_COLLECTION_MANIFEST_SHA256 = "60f4982dbfd08fbf1702dc22bf1635c4b6fe17182a4d1ca40d06ba387fedb2da"
MODEL_GENERATION_CONFIG_SHA256 = "d4226bbe3117d2d253ba4609720ba82c6c4ce4627a9a6ae05387c78983ac03de"
SOURCE_SHA256 = {
    "benchmarks/run_one.py": "976d5a19d07ceb02d8de975b5a0d5dd216f9ac42d414d2318f5a65c3ce46c484",
    "benchmarks/resum_context.py": "24eb1c797319da02196c72050ee0cfe5f653df1b143a2926b4f59bbdbe13d426",
    "benchmarks/resum_collect.py": "071e5b95f146b2e06bc12b59ddaa1654ad385496b3b145bc440c4ae11ee18178",
    "benchmarks/resum_training.py": TRAINER_SHA256,
    "benchmarks/patches/resum_bf16_topk0_server.py": "b70288df36268159b2d1804d70c12ef9c1c2ae7d31bb6185efd0a23d72247019",
}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def check_sources() -> None:
    for name, expected in SOURCE_SHA256.items():
        if prior.sha256(ROOT / name) != expected:
            raise ValueError(f"Source digest changed: {name}")
    if prior.sha256(ROOT / "benchmarks/resum_task_splits.json") != SPLIT_SHA256:
        raise ValueError("Canonical task split changed")
    support = {"benchmarks/patches/resum_lora_chunk_candidate.py": prior.HELPER_SHA256,
               "benchmarks/resum_adapter_parity.py": prior.ADAPTER_PARITY_SHA256}
    support.update({f"benchmarks/patches/{name}": digest
                    for name, digest in prior.PATCH_SHA256.items()})
    for name, expected in support.items():
        if prior.sha256(ROOT / name) != expected:
            raise ValueError(f"Train-step support digest changed: {name}")


def check_batch() -> tuple[Path, dict]:
    prepared = (BATCH / "prepared_rollouts.json").resolve()
    manifest = read_json(BATCH / "collection_manifest.json")
    launch = read_json(BATCH / "launch_manifest.json")
    config = read_json(BATCH / "server_config.json")
    invocation = read_json(BATCH / "server_invocation.json")
    if (manifest.get("code_sha256") != {k: v for k, v in SOURCE_SHA256.items()
                                            if not k.startswith("benchmarks/patches/")}
            or launch.get("source_sha256") != SOURCE_SHA256
            or manifest.get("split_sha256") != SPLIT_SHA256
            or manifest.get("base_checkpoint_sha256") != CHECKPOINT_SHA256
            or launch.get("base_checkpoint_sha256") != CHECKPOINT_SHA256
            or launch.get("parent_server_config_sha256") != PARENT_SERVER_CONFIG_SHA256
            or launch.get("parent_collection_manifest_sha256") != PARENT_COLLECTION_MANIFEST_SHA256
            or launch.get("model_generation_config_sha256") != MODEL_GENERATION_CONFIG_SHA256
            or manifest.get("server_config_sha256") != SERVER_CONFIG_SHA256
            or launch.get("server_config_sha256") != SERVER_CONFIG_SHA256
            or prior.sha256(BATCH / "server_config.json") != SERVER_CONFIG_SHA256
            or invocation.get("server_config_sha256") != SERVER_CONFIG_SHA256
            or invocation.get("argv") != config.get("argv")):
        raise ValueError("Fresh collection source/config/checkpoint provenance differs")
    if (manifest.get("batch") != "base-rich-4079" or manifest.get("model") != "gemma-4-31b-it"
            or manifest.get("served_model_alias") != "gemma-4-31b-it"
            or manifest.get("policy_checkpoint") is not None
            or launch.get("purpose") != "fresh #129 rich_4079 BF16 base recollection"
            or Path(launch.get("output_root", "")).resolve() != BATCH.parent.resolve()
            or config.get("gpus") != "0,1,5"):
        raise ValueError("This is not the fresh isolated #129 BF16 batch")
    argv = config["argv"]
    if (argv.count("--override-generation-config") != 1
            or json.loads(argv[argv.index("--override-generation-config") + 1]) != {"top_k": 0}):
        raise ValueError("Server configuration does not enforce top_k=0")
    log = (BATCH / "server_startup.log").read_text()
    if not (re.search(r"'override_generation_config': \{'top_k': 0\}", log)
            and re.search(r"Default vLLM sampling parameters.*'top_k': 0", log)):
        raise ValueError("Server startup log lacks effective top_k=0 evidence")
    jobs = manifest.get("jobs", [])
    if len(jobs) != 4 or {(j.get("task_id"), j.get("task_number"), j.get("seed"))
                          for j in jobs} != {("rich_4079", 129, s) for s in (42, 43, 44, 45)}:
        raise ValueError("Fresh batch must declare exactly four #129 seeds")
    if not prepared.is_file():
        raise ValueError("Fresh batch is incomplete: prepared_rollouts.json is missing")
    records = read_json(prepared)
    if not isinstance(records, list) or len(records) != 4:
        raise ValueError("Fresh prepared JSON must contain four records")
    for job in jobs:
        run_dir = BATCH / "rich_4079" / f"seed_{job['seed']}"
        if Path(job.get("run_dir", "")).resolve() != run_dir.resolve():
            raise ValueError("Job points outside the fresh batch")
        result = read_json(run_dir / "result.json")
        if (result.get("status") != "complete" or result.get("instance_id") != "rich_4079"
                or result.get("server_config_sha256") != SERVER_CONFIG_SHA256
                or result.get("model") != "gemma-4-31b-it"
                or result.get("policy_version") != "base"
                or result.get("policy_base") != "gemma-4-31b-it"
                or result.get("sampling", {}).get("seed") != job["seed"]
                or not isinstance(result.get("verification", {}).get("resolved"), bool)):
            raise ValueError(f"Seed {job['seed']} lacks a completed exact BF16 grader result")
        if prior.sha256(run_dir / "server_config.json") != SERVER_CONFIG_SHA256:
            raise ValueError(f"Seed {job['seed']} server snapshot differs")
        calls = [json.loads(line) for line in (run_dir / "training_calls.jsonl").read_text().splitlines()
                 if line.strip()]
        if not calls or any(call.get("rollout_id") != result.get("rollout_id") for call in calls):
            raise ValueError(f"Seed {job['seed']} capture differs from its grader rollout ID")
    # Production preparation verifies every prompt/completion token ID and selected
    # logprob against the actual vLLM response, plus context and policy provenance.
    with tempfile.TemporaryDirectory(prefix="resum-topk0-129-check-") as temporary:
        output = Path(temporary) / "prepared.json"
        args = argparse.Namespace(run_dirs=[BATCH / "rich_4079" / f"seed_{s}"
                                                 for s in (42, 43, 44, 45)],
                                  policy_version="base", base_checkpoint_sha256=CHECKPOINT_SHA256,
                                  output=output)
        prior.training.prepare_rollouts(args)
        if json.loads(output.read_text()) != records:
            raise ValueError("Prepared JSON differs from four exact graded captures")
    return prepared, manifest


def preflight(base: Path, output: Path) -> tuple[dict, list[str]]:
    check_sources()
    prepared, _ = check_batch()
    evidence = prior.validate_rollouts(prepared, base, fallback=True)
    if evidence["task_id"] != "rich_4079" or evidence["base_checkpoint_sha256"] != CHECKPOINT_SHA256:
        raise ValueError("Rollouts differ from the fresh #129 BF16 checkpoint")
    prior.validate_host_and_gpus()
    return evidence, prior.command(prepared, base, output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=ROOT / "models/gemma-4-31b-it")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not (ROOT / "benchmarks/.venv/bin/torchrun").is_file():
        raise ValueError("Pinned torchrun is missing")
    evidence, argv = preflight(args.base.resolve(), args.output.resolve())
    print(json.dumps({"diagnostic_only": True, "trainer_sha256": TRAINER_SHA256,
                      "input": evidence, "gpus": "0,1,5", "memory_max_gib": 224,
                      "runtime_max_seconds": 86400}, indent=2))
    print("REVIEW ONLY; command not executed:\n" + shlex.join(argv))


if __name__ == "__main__":
    main()
