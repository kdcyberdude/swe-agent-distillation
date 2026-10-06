"""Read-only, fail-closed serving provenance capture for the QAT lab.

Capture before and after a rollout with the same PID. A matching capture proves
configuration and on-disk identity, not the bytes already resident in vLLM.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
from urllib.parse import urlsplit
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[2]
MODEL = "gemma-4-31b-it-qat-w4a16-ct"
MODEL_PATH = (ROOT / "models" / MODEL).resolve()
TOKENIZER_FILES = ("config.json", "generation_config.json", "tokenizer.json",
                   "tokenizer_config.json", "chat_template.jinja", "special_tokens_map.json")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def option(argv: list[str], name: str) -> str:
    if argv.count(name) != 1:
        raise ValueError(f"expected exactly one {name} in server argv")
    position = argv.index(name) + 1
    if position == len(argv) or argv[position].startswith("--"):
        raise ValueError(f"missing {name} value")
    return argv[position]


def proc_identity(pid: int, expected_argv: list[str]) -> dict:
    directory = Path("/proc") / str(pid)
    command = [part.decode() for part in (directory / "cmdline").read_bytes().split(b"\0") if part]
    if command != expected_proc_argv(expected_argv):
        raise ValueError("live PID command line differs from archived server argv")
    # Field 22 is process start time in clock ticks; account for spaces in comm.
    stat = (directory / "stat").read_text()
    tail = stat.rsplit(") ", 1)[1].split()
    return {"pid": pid, "start_ticks": int(tail[19]), "cmdline_sha256":
            hashlib.sha256((directory / "cmdline").read_bytes()).hexdigest()}


def expected_proc_argv(argv: list[str]) -> list[str]:
    """Account for the exact interpreter named by an installed CLI script."""
    with Path(argv[0]).open("rb") as script:
        first = script.readline().decode("utf-8").strip()
    if not first.startswith("#!"):
        return argv
    shebang = first[2:].strip().split()
    if len(shebang) != 1 or not Path(shebang[0]).is_absolute():
        raise ValueError("Unsupported server CLI shebang")
    return [shebang[0], *argv]


def models_at(base_url: str) -> dict:
    parsed = urlsplit(base_url)
    if parsed.scheme != "http" or parsed.hostname not in ("127.0.0.1", "localhost", "::1") or parsed.path.rstrip("/") != "/v1":
        raise ValueError("base URL must be a loopback HTTP /v1 endpoint")
    with urlopen(base_url.rstrip("/") + "/models", timeout=10) as response:
        return json.load(response)


def stable_models_response(response: dict) -> dict:
    """Discard only per-request vLLM model-card timestamps and permission IDs."""
    data = response.get("data")
    if not isinstance(data, list):
        raise ValueError("/models response lacks data")
    models = []
    for model in data:
        item = {key: value for key, value in model.items() if key != "created"}
        item["permission"] = [
            {key: value for key, value in grant.items() if key not in ("id", "created")}
            for grant in model.get("permission", [])
        ]
        models.append(item)
    return {**{key: value for key, value in response.items() if key != "data"}, "data": models}


def adapter_identity(directory: Path, *, expected_sha: str, version: str) -> dict:
    directory = directory.resolve(strict=True)
    config_path = directory / "adapter_config.json"
    manifest_path = directory / "adapter_manifest.json"
    weights_path = directory / "adapter_model.safetensors"
    state_path = directory / "training_state.json"
    config = json.loads(config_path.read_text())
    manifest = json.loads(manifest_path.read_text())
    state = json.loads(state_path.read_text())
    if (config.get("r"), config.get("lora_alpha")) != (32, 64):
        raise ValueError("adapter is not rank 32, alpha 64")
    if Path(config.get("base_model_name_or_path", "")).resolve() != MODEL_PATH:
        raise ValueError("adapter base model path differs")
    if (manifest.get("tensor_sha256") != expected_sha or
            manifest.get("safetensors_file_sha256") != sha256(weights_path) or
            state.get("adapter_sha256") != expected_sha or
            state.get("policy_version") != version):
        raise ValueError("adapter bytes, tensor ID, or training version differ")
    return {"path": str(directory), "tensor_sha256": expected_sha,
            "weights_sha256": sha256(weights_path),
            "config_sha256": sha256(config_path),
            "manifest_sha256": sha256(manifest_path),
            "training_state_sha256": sha256(state_path),
            "rank": 32, "alpha": 64, "policy_version": version}


def capture(*, server_config: Path, base_url: str, pid: int, source_sha256: str,
            policy_version: str, adapter_alias: str | None = None,
            adapter_sha256: str | None = None,
            models_response: dict | None = None,
            process_identity: dict | None = None) -> dict:
    config = json.loads(server_config.read_text())
    argv = config.get("argv")
    if not isinstance(argv, list) or any(not isinstance(item, str) for item in argv):
        raise ValueError("server argv missing")
    if Path(config.get("model_path", "")).resolve() != MODEL_PATH:
        raise ValueError("server model path differs from QAT checkpoint")
    if Path(argv[2]).resolve() != MODEL_PATH or option(argv, "--served-model-name") != MODEL:
        raise ValueError("server argv model path or alias differs")
    parsed = urlsplit(base_url)
    if (parsed.scheme != "http" or parsed.hostname not in ("127.0.0.1", "localhost", "::1")
            or parsed.path.rstrip("/") != "/v1" or option(argv, "--host") != parsed.hostname
            or option(argv, "--port") != str(parsed.port or 80)):
        raise ValueError("server endpoint differs from archived argv")
    if int(option(argv, "--max-model-len")) < 32768:
        raise ValueError("server context is below 32,768")
    if not re.fullmatch(r"[0-9a-f]{64}", source_sha256):
        raise ValueError("source SHA256 must be explicit")
    source_path = MODEL_PATH / "model.safetensors"
    if sha256(source_path) != source_sha256:
        raise ValueError("on-disk QAT source bytes differ")
    files = {name: sha256(MODEL_PATH / name) for name in TOKENIZER_FILES
             if (MODEL_PATH / name).is_file()}
    if not {"config.json", "generation_config.json", "tokenizer_config.json"} <= files.keys():
        raise ValueError("model configuration or chat template source missing")
    generation = json.loads((MODEL_PATH / "generation_config.json").read_text())
    tokenizer = json.loads((MODEL_PATH / "tokenizer_config.json").read_text())
    template = tokenizer.get("chat_template")
    if template is None and "chat_template.jinja" in files:
        template = (MODEL_PATH / "chat_template.jinja").read_text()
    if not isinstance(template, str) or not template:
        raise ValueError("tokenizer chat template missing")
    adapter = None
    if policy_version == "base":
        if "--lora-modules" in argv or adapter_alias or adapter_sha256:
            raise ValueError("base identity cannot load or name an adapter")
        served_alias = MODEL
        checkpoint = "kaggle:google/gemma-4/other/gemma-4-31b-it-qat-w4a16-ct/2"
    else:
        if not adapter_alias or not adapter_sha256 or not re.fullmatch(r"[0-9a-f]{64}", adapter_sha256):
            raise ValueError("updated policy requires alias and adapter tensor SHA256")
        if "--enable-lora" not in argv or int(option(argv, "--max-lora-rank")) < 32:
            raise ValueError("server does not enable rank-32 LoRA")
        module = option(argv, "--lora-modules")
        if not module.startswith(adapter_alias + "="):
            raise ValueError("adapter alias differs from server module")
        adapter = adapter_identity(Path(module.split("=", 1)[1]),
                                   expected_sha=adapter_sha256, version=policy_version)
        served_alias, checkpoint = adapter_alias, adapter_sha256
    response = models_response if models_response is not None else models_at(base_url)
    models = response.get("data")
    if not isinstance(models, list):
        raise ValueError("/models response lacks data")
    by_id = {item.get("id"): item for item in models}
    if MODEL not in by_id or served_alias not in by_id:
        raise ValueError("/models does not list expected base and policy alias")
    if Path(by_id[MODEL].get("root", "")).resolve() != MODEL_PATH:
        raise ValueError("/models base root differs")
    if int(by_id[MODEL].get("max_model_len", 0)) < 32768:
        raise ValueError("/models context is below 32,768")
    process = process_identity if process_identity is not None else proc_identity(pid, argv)
    if process.get("pid") != pid or not process.get("start_ticks"):
        raise ValueError("live process identity missing")
    return {"schema_version": 1, "attestation_level": "configuration_and_disk_only",
            "loaded_bytes_verified": False, "base_url": base_url,
            "server_config_sha256": sha256(server_config), "server_argv": argv,
            "process": process, "models_response": response,
            "model_path": str(MODEL_PATH), "source_sha256": source_sha256,
            "source_file": str(source_path), "model_files_sha256": files,
            "generation_defaults": {key: generation.get(key) for key in ("temperature", "top_p", "top_k")},
            "chat_template_sha256": hashlib.sha256(template.encode()).hexdigest(),
            "vllm_version": config.get("vllm_version"),
            "engine": {key: option(argv, key) for key in
                       ("--pipeline-parallel-size", "--max-model-len", "--max-num-seqs")
                       if key in argv},
            "policy_version": policy_version, "served_alias": served_alias,
            "policy_checkpoint": checkpoint, "adapter": adapter}


def compare(before: dict, after: dict, run_dirs: list[Path]) -> dict:
    if before.get("loaded_bytes_verified") is not False or after.get("loaded_bytes_verified") is not False:
        raise ValueError("unknown loaded-byte attestation field")
    stable = ("base_url", "server_config_sha256", "server_argv", "process", "model_path",
              "source_sha256", "model_files_sha256", "chat_template_sha256",
              "generation_defaults", "vllm_version", "engine", "policy_version", "served_alias",
              "policy_checkpoint", "adapter")
    for key in stable:
        if before.get(key) != after.get(key):
            raise ValueError(f"server identity changed: {key}")
    if stable_models_response(before.get("models_response", {})) != stable_models_response(after.get("models_response", {})):
        raise ValueError("/models response changed")
    if not run_dirs:
        raise ValueError("no rollout directories supplied")
    verified = []
    for directory in run_dirs:
        result = json.loads((directory / "result.json").read_text())
        if (result.get("status") != "complete" or
                result.get("server_config_sha256") != before["server_config_sha256"] or
                result.get("served_model_alias") != before["served_alias"] or
                result.get("policy_version") != before["policy_version"] or
                result.get("policy_checkpoint") != before["policy_checkpoint"]):
            raise ValueError(f"{directory}: rollout result differs from captured policy")
        calls = [json.loads(line) for line in (directory / "training_calls.jsonl").read_text().splitlines()
                 if line.strip()]
        if not calls or len(calls) != result.get("model_calls"):
            raise ValueError(f"{directory}: captured call count incomplete")
        for call in calls:
            if (call.get("served_model") != before["served_alias"] or
                    call.get("checkpoint_id") != before["policy_checkpoint"] or
                    call.get("policy_version") != before["policy_version"] or
                    (call.get("sampling") or {}).get("top_k") != 0 or
                    (call.get("sampling") or {}).get("temperature") != 1.0 or
                    (call.get("sampling") or {}).get("top_p") != 1.0):
                raise ValueError(f"{directory}: call policy or sampler differs")
        verified.append({"run_dir": str(directory), "result_sha256": sha256(directory / "result.json"),
                         "calls_sha256": sha256(directory / "training_calls.jsonl")})
    return {"status": "configuration_matched", "loaded_bytes_verified": False,
            "learner_server_parity_verified": False, "source_sha256": before["source_sha256"],
            "policy_checkpoint": before["policy_checkpoint"], "rollouts": verified}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    capture_cmd = sub.add_parser("capture")
    capture_cmd.add_argument("--server-config", required=True, type=Path)
    capture_cmd.add_argument("--base-url", required=True)
    capture_cmd.add_argument("--pid", required=True, type=int)
    capture_cmd.add_argument("--source-sha256", required=True)
    capture_cmd.add_argument("--policy-version", required=True)
    capture_cmd.add_argument("--adapter-alias")
    capture_cmd.add_argument("--adapter-sha256")
    capture_cmd.add_argument("--output", required=True, type=Path)
    compare_cmd = sub.add_parser("compare")
    compare_cmd.add_argument("--before", required=True, type=Path)
    compare_cmd.add_argument("--after", required=True, type=Path)
    compare_cmd.add_argument("--run-dir", required=True, type=Path, action="append")
    compare_cmd.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.action == "capture":
        record = capture(server_config=args.server_config, base_url=args.base_url, pid=args.pid,
                         source_sha256=args.source_sha256, policy_version=args.policy_version,
                         adapter_alias=args.adapter_alias, adapter_sha256=args.adapter_sha256)
    else:
        record = compare(json.loads(args.before.read_text()), json.loads(args.after.read_text()), args.run_dir)
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.write_text(json.dumps(record, indent=2) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
