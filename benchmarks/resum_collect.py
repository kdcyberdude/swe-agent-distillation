"""Collect isolated BF16 ReSum rollouts and prepare exact-token GRPO input.

The base batch runs four fresh seeds on each of the first four training_smoke
tasks. The second batch uses the remaining four tasks, but collection is gated
until run_one can serve and record an updated adapter's version/checkpoint.
Collection uses an already-running BF16 server; it does not start a server.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import threading
from pathlib import Path
from urllib.request import urlopen

from resum_training import base_checkpoint_sha256, verify_adapter_manifest


ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / "benchmarks/resum_task_splits.json"
RESULTS = ROOT / "benchmarks/results/resum/training_collection"
AGENT_PYTHON = ROOT / "benchmarks/agent-env/bin/python"
MODEL = "gemma-4-31b-it"
SEEDS = (42, 43, 44, 45)
EXTENSION_BATCH = "base-rich-4079"
CONTEXT = 32768
OUTPUT_TOKENS = 8192
MAX_STEPS = 60
TOOL_TIMEOUT_SECONDS = 300
CODE_FILES = ("benchmarks/run_one.py", "benchmarks/resum_context.py",
              "benchmarks/resum_collect.py", "benchmarks/resum_training.py")
ACTIVE: set[subprocess.Popen] = set()
ACTIVE_LOCK = threading.Lock()
STOP = threading.Event()


def selected_tasks(batch: str) -> list[dict]:
    splits = json.loads(SPLITS.read_text())
    smoke = splits["training_smoke"]
    if len(smoke) != 8 or len({task["instance_id"] for task in smoke}) != 8:
        raise ValueError("Expected eight distinct frozen training_smoke tasks")
    training = {task["instance_id"] for task in splits["training"]}
    validation = {task["instance_id"] for task in splits["validation"]}
    if any(task["instance_id"] not in training or task["instance_id"] in validation
           for task in smoke):
        raise ValueError("Training smoke overlaps validation or leaves the training split")
    if batch == EXTENSION_BATCH:
        extension = [task for task in splits["training"]
                     if task["instance_id"] == "rich_4079" and task["task_number"] == 129]
        if (len(extension) != 1 or "rich_4079" in validation
                or "rich_4079" in {task["instance_id"] for task in smoke}):
            raise ValueError("#129 rich_4079 must be a distinct frozen training task")
        return extension
    return smoke[:4] if batch == "base" else smoke[4:]


def policy_version(batch: str) -> str:
    return "base" if batch in ("base", EXTENSION_BATCH) else batch


def jobs(batch: str, output_root: Path) -> list[dict]:
    return [{"batch": batch, "task_id": task["instance_id"],
             "task_number": task["task_number"], "seed": seed,
             "run_dir": output_root / batch / task["instance_id"] / f"seed_{seed}"}
            for task in selected_tasks(batch) for seed in SEEDS]


def manifest(batch: str, output_root: Path, server_config_sha256: str | None = None,
             adapter_alias: str | None = None, checkpoint_id: str | None = None,
             base_checkpoint_digest: str | None = None) -> dict:
    return {"schema_version": 1, "batch": batch, "model": MODEL,
            "split_sha256": hashlib.sha256(SPLITS.read_bytes()).hexdigest(),
            "code_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                            for name in CODE_FILES},
            "server_config_sha256": server_config_sha256,
            "served_model_alias": adapter_alias or MODEL,
            "policy_checkpoint": checkpoint_id,
            "base_checkpoint_sha256": base_checkpoint_digest,
            "history_mode": "summary", "context": CONTEXT,
            "max_output_tokens": OUTPUT_TOKENS, "max_steps": MAX_STEPS,
            "tool_timeout_seconds": TOOL_TIMEOUT_SECONDS,
            "temperature": 1.0, "top_p": 1.0,
            "jobs": [{**job, "run_dir": str(job["run_dir"])}
                     for job in jobs(batch, output_root)]}


def save_manifest(batch: str, output_root: Path, server_config: Path | None = None,
                  adapter_alias: str | None = None, checkpoint_id: str | None = None,
                  base_checkpoint_digest: str | None = None) -> None:
    path = output_root / batch / "collection_manifest.json"
    existing = json.loads(path.read_text()) if path.exists() else None
    server_sha = (hashlib.sha256(server_config.read_bytes()).hexdigest()
                  if server_config is not None else
                  existing.get("server_config_sha256") if existing else None)
    if server_sha is None:
        raise ValueError("A server configuration is required for a new collection manifest")
    if existing and adapter_alias is None:
        adapter_alias = existing.get("served_model_alias")
    if existing and checkpoint_id is None:
        checkpoint_id = existing.get("policy_checkpoint")
    if base_checkpoint_digest is None:
        base_checkpoint_digest = (existing.get("base_checkpoint_sha256") if existing else
                                  base_checkpoint_sha256(ROOT / "models" / MODEL))
    expected = manifest(batch, output_root, server_sha, adapter_alias, checkpoint_id,
                        base_checkpoint_digest)
    if path.exists():
        if existing != expected:
            raise ValueError(f"Collection manifest changed: {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(expected, indent=2))


def read_result(run_dir: Path) -> dict:
    path = run_dir / "result.json"
    if not path.exists():
        raise ValueError(f"Missing run result: {path}")
    return json.loads(path.read_text())


def validate_episode(job: dict, *, policy_version: str,
                     checkpoint_id: str | None = None,
                     server_sha256: str | None = None,
                     served_alias: str | None = None) -> dict:
    run_dir = job["run_dir"]
    result = read_result(run_dir)
    expected = {"status": "complete", "instance_id": job["task_id"],
                "model": MODEL, "harness": "mini-swe-agent",
                "context_window": CONTEXT, "history_mode": "summary",
                "max_output_tokens_per_call": OUTPUT_TOKENS,
                "max_steps": MAX_STEPS, "tool_timeout_seconds": TOOL_TIMEOUT_SECONDS,
                "capture_training_data": True}
    for key, value in expected.items():
        if result.get(key) != value:
            raise ValueError(f"{run_dir}: {key}={result.get(key)!r}, expected {value!r}")
    if policy_version != "base" and (result.get("policy_version") != policy_version
                                     or result.get("policy_checkpoint") != checkpoint_id
                                     or result.get("served_model_alias") != served_alias
                                     or result.get("summary_model_alias") != MODEL):
        raise ValueError(f"{run_dir}: updated policy or frozen summary provenance differs")
    sampling = result.get("sampling") or {}
    if (sampling.get("seed") != job["seed"] or sampling.get("temperature") != 1.0
            or sampling.get("top_p") != 1.0):
        raise ValueError(f"{run_dir}: sampling settings or seed differ")
    if not isinstance((result.get("verification") or {}).get("resolved"), bool):
        raise ValueError(f"{run_dir}: missing held-out grader reward")
    if not result.get("grader_version") or not result.get("grader_image_id"):
        raise ValueError(f"{run_dir}: missing grader provenance")
    if server_sha256 is not None:
        snapshot = run_dir / "server_config.json"
        if (result.get("server_config_sha256") != server_sha256 or not snapshot.is_file()
                or hashlib.sha256(snapshot.read_bytes()).hexdigest() != server_sha256):
            raise ValueError(f"{run_dir}: server configuration provenance differs from manifest")
    if policy_version == "base" and not result.get("model_revision"):
        raise ValueError(f"{run_dir}: missing BF16 model revision")
    calls_path = run_dir / "training_calls.jsonl"
    requests_path = run_dir / "context_requests.jsonl"
    if not calls_path.is_file() or not requests_path.is_file():
        raise ValueError(f"{run_dir}: missing exact-token capture")
    calls = [json.loads(line) for line in calls_path.read_text().splitlines() if line.strip()]
    if not calls or len(calls) != result.get("model_calls"):
        raise ValueError(f"{run_dir}: captured calls are incomplete")
    for call in calls:
        if (not call.get("training_eligible") or call.get("policy_version") != policy_version
                or call.get("policy_base") != MODEL or call.get("policy_precision") != "bf16"
                or call.get("served_model") != (served_alias or MODEL)):
            raise ValueError(f"{run_dir}: ineligible or wrong-policy capture")
        if policy_version == "base" and call.get("checkpoint_id") != result["model_revision"]:
            raise ValueError(f"{run_dir}: capture checkpoint differs from BF16 model revision")
        if checkpoint_id is not None and call.get("checkpoint_id") != checkpoint_id:
            raise ValueError(f"{run_dir}: checkpoint does not match expected adapter/base")
    return result


def check_server(base_url: str, server_config: Path, *, batch: str = "base",
                 adapter_alias: str | None = None, checkpoint_id: str | None = None) -> None:
    config = json.loads(server_config.read_text())
    if Path(config.get("model_path", "")).resolve() != (ROOT / "models" / MODEL).resolve():
        raise ValueError("Server configuration does not point to the BF16 base checkpoint")
    argv = config.get("argv", [])
    if policy_version(batch) == "base":
        if "--enable-lora" in argv or "--lora-modules" in argv:
            raise ValueError("Base rollout server must not have an adapter loaded")
    else:
        if "--enable-lora" not in argv or "--lora-modules" not in argv:
            raise ValueError("Updated-policy server must load the adapter")
        if ("--max-lora-rank" not in argv
                or int(argv[argv.index("--max-lora-rank") + 1]) < 32):
            raise ValueError("Updated-policy server must allow rank-32 LoRA")
        module = argv[argv.index("--lora-modules") + 1]
        if not module.startswith(f"{adapter_alias}="):
            raise ValueError("LoRA alias differs from requested served model")
        adapter_dir = Path(module.split("=", 1)[1])
        state = json.loads((adapter_dir / "training_state.json").read_text())
        if state.get("policy_version") != batch or state.get("adapter_sha256") != checkpoint_id:
            raise ValueError("Loaded adapter identity differs from training state")
        adapter_config = json.loads((adapter_dir / "adapter_config.json").read_text())
        if (state.get("rank"), state.get("alpha")) != (32, 64) or (
                adapter_config.get("r"), adapter_config.get("lora_alpha")) != (32, 64):
            raise ValueError("Adapter rank/alpha differ from rank-32 training configuration")
        verify_adapter_manifest(adapter_dir, checkpoint_id)
    if "--served-model-name" not in argv or argv[argv.index("--served-model-name") + 1] != MODEL:
        raise ValueError("Server configuration has the wrong served model name")
    url = base_url.rstrip("/")
    if not url.endswith("/v1"):
        url += "/v1"
    with urlopen(url + "/models", timeout=10) as response:
        models = json.load(response).get("data", [])
    available = {model.get("id") for model in models}
    if MODEL not in available or (policy_version(batch) != "base" and adapter_alias not in available):
        raise ValueError(f"Server at {url} must serve frozen {MODEL} and requested policy alias")


def run_command(job: dict, *, base_url: str, server_config: Path | None = None,
                adapter_alias: str | None = None, checkpoint_id: str | None = None) -> list[str]:
    args = [str(AGENT_PYTHON), str(ROOT / "benchmarks/run_one.py"),
            "--model", MODEL, "--harness", "mini-swe-agent",
            "--instance", job["task_id"], "--base-url", base_url,
            "--output-dir", str(job["run_dir"]), "--context", str(CONTEXT),
            "--history-mode", "summary", "--max-output-tokens", str(OUTPUT_TOKENS),
            "--temperature", "1", "--top-p", "1", "--seed", str(job["seed"]),
            "--max-steps", str(MAX_STEPS), "--tool-timeout-seconds", str(TOOL_TIMEOUT_SECONDS),
            "--capture-training-data"]
    if server_config is not None:
        args += ["--server-config", str(server_config)]
    if policy_version(job["batch"]) != "base":
        args += ["--served-model-alias", adapter_alias,
                 "--summary-model-alias", MODEL,
                 "--policy-version", job["batch"],
                 "--policy-checkpoint", checkpoint_id]
    return args


def stop_process(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=10)
    except ProcessLookupError:
        pass
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()


def cleanup_owned_containers(run_dirs: list[Path]) -> None:
    """Remove only sandbox containers whose workspace mount belongs to these jobs."""
    listing = subprocess.run(["docker", "ps", "-q", "--filter", "ancestor=gemma-swe-sandbox:public"],
                             capture_output=True, text=True, timeout=20, check=True)
    if not listing.stdout.strip():
        return
    details = subprocess.run(["docker", "inspect", *listing.stdout.split()],
                             capture_output=True, text=True, timeout=20, check=True)
    owned = {directory.resolve() for directory in run_dirs}
    for container in json.loads(details.stdout):
        if any(mount.get("Type") == "bind" and mount.get("Destination") == "/workspace"
               and any(Path(mount["Source"]).resolve().is_relative_to(directory)
                       for directory in owned)
               for mount in container.get("Mounts", [])):
            subprocess.run(["docker", "rm", "-f", container["Id"]],
                           capture_output=True, timeout=30, check=True)


def stop_active(run_dirs: list[Path]) -> None:
    STOP.set()
    with ACTIVE_LOCK:
        processes = list(ACTIVE)
    for process in processes:
        stop_process(process)
    cleanup_owned_containers(run_dirs)


def collect_one(job: dict, *, base_url: str, server_config: Path,
                timeout_seconds: int, retry_partial: bool,
                adapter_alias: str | None = None,
                checkpoint_id: str | None = None) -> dict:
    if STOP.is_set():
        raise RuntimeError("Collection stopped")
    run_dir = job["run_dir"]
    server_sha = hashlib.sha256(server_config.read_bytes()).hexdigest()
    output = run_dir / "result.json"
    force = False
    if output.exists():
        result = read_result(run_dir)
        if result.get("status") == "complete":
            validate_episode(job, policy_version=policy_version(job["batch"]), server_sha256=server_sha,
                             checkpoint_id=checkpoint_id, served_alias=adapter_alias)
            return {"run_dir": str(run_dir), "status": "reused"}
        if not retry_partial:
            raise ValueError(f"Partial episode in {run_dir}; inspect it, then rerun with "
                             "--retry-partial to archive and replace that attempt")
        force = True
    elif run_dir.exists() and any(run_dir.iterdir()):
        if not retry_partial:
            raise ValueError(f"Unfinished episode in {run_dir}; inspect it, then rerun with "
                             "--retry-partial to archive and replace that attempt")
        force = True
    run_dir.mkdir(parents=True, exist_ok=True)
    command = run_command(job, base_url=base_url, server_config=server_config,
                          adapter_alias=adapter_alias, checkpoint_id=checkpoint_id)
    if force:
        command.append("--force-resume")
    with (run_dir / "collector.log").open("a") as log:
        with ACTIVE_LOCK:
            if STOP.is_set():
                raise RuntimeError("Collection stopped before episode launch")
            process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=True)
            ACTIVE.add(process)
        try:
            try:
                returncode = process.wait(timeout=timeout_seconds)
            except subprocess.TimeoutExpired as exc:
                stop_process(process)
                cleanup_owned_containers([run_dir])
                raise TimeoutError(f"Episode exceeded {timeout_seconds}s: {run_dir}; "
                                   "partial capture kept, rerun with --retry-partial") from exc
        finally:
            with ACTIVE_LOCK:
                ACTIVE.discard(process)
    if STOP.is_set():
        raise RuntimeError(f"Collection stopped; partial capture kept in {run_dir}")
    if returncode:
        raise RuntimeError(f"Agent exited {returncode}: {run_dir}/collector.log; "
                           "partial capture kept, rerun with --retry-partial")
    validate_episode(job, policy_version=policy_version(job["batch"]), server_sha256=server_sha,
                     checkpoint_id=checkpoint_id, served_alias=adapter_alias)
    return {"run_dir": str(run_dir), "status": "complete"}


def collect(args: argparse.Namespace) -> None:
    if args.server_config is None:
        raise ValueError("--server-config is required to record BF16 server provenance")
    if policy_version(args.batch) != "base" and (not args.adapter_alias or args.adapter_alias == MODEL
                                 or not args.checkpoint_id
                                 or not re.fullmatch(r"[0-9a-f]{64}", args.checkpoint_id)):
        raise ValueError("Updated collection requires a distinct --adapter-alias and adapter SHA256 --checkpoint-id")
    base_url = args.base_url.rstrip("/")
    if not base_url.endswith("/v1"):
        base_url += "/v1"
    check_server(base_url, args.server_config, batch=args.batch,
                 adapter_alias=args.adapter_alias, checkpoint_id=args.checkpoint_id)
    save_manifest(args.batch, args.output_root, args.server_config,
                  args.adapter_alias, args.checkpoint_id)
    batch_jobs = jobs(args.batch, args.output_root)
    STOP.clear()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(collect_one, job, base_url=base_url,
                               server_config=args.server_config,
                               timeout_seconds=args.timeout_seconds,
                               retry_partial=args.retry_partial,
                               adapter_alias=args.adapter_alias,
                               checkpoint_id=args.checkpoint_id) for job in batch_jobs]
        try:
            for future in as_completed(futures):
                print(json.dumps(future.result()), flush=True)
        except BaseException:
            stop_active([job["run_dir"] for job in batch_jobs])
            for future in futures:
                future.cancel()
            raise


def prepare(args: argparse.Namespace) -> None:
    batch_jobs = jobs(args.batch, args.output_root)
    if args.batch == "update-1" and not args.checkpoint_id:
        raise ValueError("--checkpoint-id is required for updated-adapter rollouts")
    if not (args.output_root / args.batch / "collection_manifest.json").is_file():
        raise ValueError("Prepare requires a collection manifest frozen before rollout")
    save_manifest(args.batch, args.output_root, args.server_config,
                  args.adapter_alias, args.checkpoint_id)
    collection = json.loads((args.output_root / args.batch / "collection_manifest.json").read_text())
    if not re.fullmatch(r"[0-9a-f]{64}", collection.get("base_checkpoint_sha256") or ""):
        raise ValueError("Collection lacks a frozen BF16 base checkpoint digest")
    server_sha = collection["server_config_sha256"]
    for job in batch_jobs:
        validate_episode(job, policy_version=policy_version(args.batch), checkpoint_id=args.checkpoint_id,
                         server_sha256=server_sha,
                         served_alias=collection["served_model_alias"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + ".tmp")
    command = [sys.executable, str(ROOT / "benchmarks/resum_training.py"),
               "prepare", "--policy-version", policy_version(args.batch),
               "--base-checkpoint-sha256", collection["base_checkpoint_sha256"],
               "--output", str(temporary),
               *(str(job["run_dir"]) for job in batch_jobs)]
    try:
        subprocess.run(command, cwd=ROOT, check=True)
        temporary.replace(args.output)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["plan", "collect", "prepare"])
    parser.add_argument("--batch", choices=["base", "update-1", EXTENSION_BATCH], required=True)
    parser.add_argument("--output-root", type=Path, default=RESULTS)
    parser.add_argument("--base-url", help="Existing BF16 vLLM server URL")
    parser.add_argument("--server-config", type=Path)
    parser.add_argument("--timeout-seconds", type=int, default=7200)
    parser.add_argument("--workers", type=int, default=2, help="Concurrent episodes (1–4)")
    parser.add_argument("--retry-partial", action="store_true",
                        help="Archive and rerun each unfinished episode once")
    parser.add_argument("--checkpoint-id", help="Expected exported adapter SHA256 for update-1")
    parser.add_argument("--adapter-alias", help="vLLM LoRA alias for updated-policy collection")
    parser.add_argument("--output", type=Path, help="Prepared trainer JSON path")
    args = parser.parse_args()
    if not 1 <= args.workers <= 4:
        parser.error("--workers must be between 1 and 4")
    if args.timeout_seconds < 1:
        parser.error("--timeout-seconds must be positive")
    args.output_root = args.output_root.resolve()
    if args.server_config is not None:
        args.server_config = args.server_config.resolve()
    if args.output is not None:
        args.output = args.output.resolve()
    if args.command == "plan":
        server_sha = (hashlib.sha256(args.server_config.read_bytes()).hexdigest()
                      if args.server_config is not None else None)
        print(json.dumps(manifest(args.batch, args.output_root, server_sha,
                                  args.adapter_alias, args.checkpoint_id), indent=2))
    elif args.command == "collect":
        if not args.base_url:
            parser.error("collect requires --base-url")
        collect(args)
    else:
        if not args.output:
            parser.error("prepare requires --output")
        prepare(args)


if __name__ == "__main__":
    main()
