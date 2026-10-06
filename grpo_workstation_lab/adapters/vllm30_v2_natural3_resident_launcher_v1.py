"""Lab-scoped, pinned direct vLLM launcher for one V2 natural-call probe.

Dry-run is read-only. Only the parent-owned, bounded systemd lease may pass
--execute; this script does not acquire GPUs, ports, or a lease by itself.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import stat

from vllm30_v2_natural3_tmp_v1 import TMP, check_tmp_path, create_tmp


ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / "grpo_workstation_lab"
EXPERIMENT_ID = "VLLM30V2NATURAL3"
UNIT = "grpo-lab-vllm30v2natural3.service"
ARTIFACT = LAB / "experiments" / EXPERIMENT_ID
MODEL = ROOT / "models/gemma-4-31b-it-qat-w4a16-ct"
VLLM = ROOT / "benchmarks/.venv/bin/vllm"
SITE = LAB / "adapters/vllm30_v2_activation_site_v4"
ADAPTERS = LAB / "adapters"
PREFLIGHT = ARTIFACT / "model_full_hash_preflight.json"

# The 23-GB weight hash was previously recorded in inventory. This launcher
# checks its file identity and size, but does not claim a fresh full-file hash.
WEIGHT_SIZE = 23_265_352_448
WEIGHT_SHA256_RECORDED = "1b9b1d622a93f02c0d33f98e502f233b5d707443af6ddc464ed0bf5498506c20"
PINNED_SHA256 = {
    "grpo_workstation_lab/adapters/vllm30_v2_natural3_tmp_v1.py": "8be0fe259e7cabe63baf56227d4ec7808ebc9bd8ed94976af3600e1a87e97dee",
    "benchmarks/.venv/lib/python3.12/site-packages/vllm/utils/network_utils.py": "383648e9374a6f2304fec91bd6a54aeb0301c009e69c267bcdc4dfbed38e20e9",
    "benchmarks/.venv/lib/python3.12/site-packages/vllm/envs.py": "fbd370b2f56ff798d373e85705c9e044ccae893ef974f2800eec4ef6f2b4fb7f",
    "benchmarks/.venv/lib/python3.12/site-packages/vllm/model_executor/models/gemma4_mm.py": "ee77a4f9884524e35219e8230a65f73eef675f2a23540cb267a25bf7029ea9b7",
    "grpo_workstation_lab/experiments/VLLM30V2NATURAL3/model_full_hash_preflight.json": "ddc360869adfab1a5fb06189bbf572dcf89a7de63cacb88eaf409e4b04558115",
    "models/gemma-4-31b-it-qat-w4a16-ct/config.json": "b100d85e571c25b688e82919d819253063a1defb0e6cee3b9b1c1fbad99bd0c2",
    "models/gemma-4-31b-it-qat-w4a16-ct/generation_config.json": "70110aa886fa7ee25ce47346d102dd29ca5f967500490b4362fc72068e1db70a",
    "models/gemma-4-31b-it-qat-w4a16-ct/processor_config.json": "32bdf45d2ad4cc29a0822ddd157a182de76644f0419a6228d151495256e9813c",
    "models/gemma-4-31b-it-qat-w4a16-ct/tokenizer.json": "cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f",
    "models/gemma-4-31b-it-qat-w4a16-ct/tokenizer_config.json": "a284d1243b62be31faa9c13e1c28cece940c4abaa7bd9ad87b94f61b40687200",
    "models/gemma-4-31b-it-qat-w4a16-ct/chat_template.jinja": "94899c0f917d93f6fe81c95744d1e8ddab2d21d39228d2e4aec1fb2a25bff413",
    "grpo_workstation_lab/inventory/model_safetensors.sha256": "b54f68f84e4c56674d8e1aca62803a4b907fa0f3ffb7ce3430f67a8624930510",
    "benchmarks/.venv/bin/vllm": "39a26dab319f89f1d16c2b14d6b9df15bbef690d85473278bbfb1eda82244d09",
    "grpo_workstation_lab/adapters/vllm30_v2_activation_v4.py": "5f40b1dfcd102c0b90db6a8e1e243fd8a4fc7342ca4c510b5aa34e793c6e5140",
    "grpo_workstation_lab/adapters/vllm30_v2_activation_site_v4/sitecustomize.py": "6d4fdf576fb9155a22beac8afa8211012d66c6677d8b5b00de15eaf4ef946150",
    "grpo_workstation_lab/adapters/vllm30_v2_capture_patch_v1.py": "f12b7924e3789ef7390ac83e1d39f04e0eda7857e9cc1902292afcab4ad71a30",
    "grpo_workstation_lab/adapters/vllm30_v2_capture_tap_v1.py": "c4c28bf740a62a68f3e3c309d111ba3eb5b90f736634a3d7b89da33b51a47057",
    "grpo_workstation_lab/adapters/vllm30_v2_resident_identity_v3.py": "ce8ad151fb169c0391546aec1d16ec743c935138f8323512ec4b0d7dd8c6fcbc",
    "grpo_workstation_lab/adapters/vllm30_v2_resident_hook_v4.py": "c17aecc3e06408cee15e1d27b7ab45a312cb5d2a01e79cb2fa7dffe1f9a5a655",
    "grpo_workstation_lab/adapters/vllm30_v2_resident_patch_v4.py": "e270f74d8dc45be13ef265e5a9c750fe9af0633d1bc1a7f50c77e8605cc2a3cd",
    "grpo_workstation_lab/adapters/vllm30_capture_tap_v1.py": "e3697eece282ed8a27b8b4f10de703043b494a5f20869c48631110f1347e73f0",
    "grpo_workstation_lab/adapters/live_sampler_binding_v1.py": "c618f4b02161ba1c5014b3c06cd0b50cf94e3afa5c024ee74a7a1474470c993d",
    "grpo_workstation_lab/adapters/vllm30_v2_capture_staged_v4/vllm/v1/worker/gpu/model_runner.py": "65e3bc2f980bcd0a57de83d416c45ad4a79eb832980c7d09553d3044721d48f1",
    "grpo_workstation_lab/adapters/vllm30_v2_capture_staged_v4/vllm/v1/engine/output_processor.py": "da707e147d5caf544f919b362429c7a3333882a831c16776846b71c6c93c0a81",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_sources() -> dict:
    if MODEL.is_symlink() or not MODEL.is_dir():
        raise RuntimeError("local model path changed")
    for relative, expected in PINNED_SHA256.items():
        path = ROOT / relative
        if not path.is_file() or path.is_symlink() or sha256(path) != expected:
            raise RuntimeError(f"pinned source changed: {relative}")
    weights = MODEL / "model.safetensors"
    if not weights.is_file() or weights.is_symlink() or weights.stat().st_size != WEIGHT_SIZE:
        raise RuntimeError("local QAT weight file identity/size changed")
    inventory_line = (LAB / "inventory/model_safetensors.sha256").read_text().strip()
    if inventory_line != f"{WEIGHT_SHA256_RECORDED}  models/gemma-4-31b-it-qat-w4a16-ct/model.safetensors":
        raise RuntimeError("recorded local weight digest changed")
    return verify_preflight()


def verify_preflight() -> dict:
    root_info = ARTIFACT.lstat()
    preflight_info = PREFLIGHT.lstat()
    if (not stat.S_ISDIR(root_info.st_mode) or root_info.st_uid != os.getuid() or
            stat.S_IMODE(root_info.st_mode) != 0o700 or
            not stat.S_ISREG(preflight_info.st_mode) or preflight_info.st_uid != os.getuid() or
            stat.S_IMODE(preflight_info.st_mode) != 0o600):
        raise RuntimeError("existing experiment root or preflight is not private")
    row = json.loads(PREFLIGHT.read_text())
    weights = MODEL / "model.safetensors"
    source = weights.stat()
    expected = {"device": source.st_dev, "inode": source.st_ino,
                "size_bytes": source.st_size, "mtime_ns": source.st_mtime_ns,
                "path": str(weights.resolve()), "sha256": WEIGHT_SHA256_RECORDED,
                "schema_version": 1}
    if any(row.get(key) != value for key, value in expected.items()):
        raise RuntimeError("full-model preflight does not match current local checkpoint")
    if (not isinstance(row.get("started_time_ns"), int) or
            not isinstance(row.get("ended_time_ns"), int) or
            row["ended_time_ns"] < row["started_time_ns"]):
        raise RuntimeError("full-model preflight timing invalid")
    return row


def argv() -> list[str]:
    # Mirrors the archived APV3SERVE0 zero-adapter PP3 server, without the
    # shared-write benchmarks/serve_model.py wrapper.
    return [
        str(VLLM), "serve", str(MODEL),
        "--served-model-name", "gemma-4-31b-it-qat-w4a16-ct",
        "--host", "127.0.0.1", "--port", "8023",
        "--pipeline-parallel-size", "3", "--max-model-len", "65536",
        "--gpu-memory-utilization", "0.75", "--max-num-seqs", "1",
        "--enable-prefix-caching", "--enable-auto-tool-choice",
        "--tool-call-parser", "gemma4", "--reasoning-parser", "gemma4",
        "--default-chat-template-kwargs", '{"enable_thinking": true}',
        "--language-model-only", "--enable-lora", "--max-lora-rank", "32",
        "--logprobs-mode", "raw_logprobs",
    ]


def launch_env(parent: dict[str, str]) -> dict[str, str]:
    # Do not inherit arbitrary service/framework flags or provider credentials.
    inherited = ("PATH", "HOME", "USER", "LOGNAME", "LANG", "LC_ALL", "TZ",
                 "XDG_RUNTIME_DIR", "LD_LIBRARY_PATH", "INVOCATION_ID")
    env = {key: parent[key] for key in inherited if key in parent}
    env.update({
        "PYTHONPATH": f"{SITE}:{ADAPTERS}",
        "PYTHONDONTWRITEBYTECODE": "1",
        "GRPO_LAB_V2_RESIDENT_ENABLE": "1",
        "GRPO_LAB_V2_IMPORT_DIR": str(ARTIFACT / "imports"),
        "GRPO_LAB_CAPTURE_DIR": str(ARTIFACT / "capture"),
        "GRPO_LAB_V2_RESIDENT_DIR": str(ARTIFACT / "resident"),
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "CUDA_VISIBLE_DEVICES": "0,1,5",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "XDG_CACHE_HOME": str(ARTIFACT / "cache"),
        "HF_HOME": str(ARTIFACT / "cache/huggingface"),
        "TRITON_CACHE_DIR": str(ARTIFACT / "cache/triton"),
        "TORCHINDUCTOR_CACHE_DIR": str(ARTIFACT / "cache/torchinductor"),
        "TORCH_EXTENSIONS_DIR": str(ARTIFACT / "cache/torch_extensions"),
        "CUDA_CACHE_PATH": str(ARTIFACT / "cache/cuda"),
        "VLLM_CACHE_ROOT": str(ARTIFACT / "cache/vllm"),
        "TMPDIR": str(TMP),
        "VLLM_RPC_BASE_PATH": str(TMP),
    })
    return env


def plan() -> dict:
    check_tmp_path()
    preflight = verify_sources()
    selected_env = launch_env(os.environ)
    return {
        "schema_version": 1,
        "experiment_id": EXPERIMENT_ID,
        "artifact_root": str(ARTIFACT),
        "service_unit_required": UNIT,
        "argv": argv(),
        "environment": selected_env,
        "source_sha256": PINNED_SHA256,
        "model_weight_sha256_recorded_not_rehashed": WEIGHT_SHA256_RECORDED,
        "model_full_hash_preflight_sha256": PINNED_SHA256[
            "grpo_workstation_lab/experiments/VLLM30V2NATURAL3/model_full_hash_preflight.json"],
        "model_full_hash_preflight_identity": {
            key: preflight[key] for key in ("device", "inode", "size_bytes", "mtime_ns")},
        "model_weight_size_bytes_checked": WEIGHT_SIZE,
        "short_private_tmpdir": str(TMP),
        "max_zmq_socket_path_bytes": len(os.fsencode(str(TMP))) + 1 + 64,
        "context_total_configured_tokens": 65536,
        "input_ceiling_tokens": 32768,
        "output_ceiling_tokens": 32768,
        "adapter_state": "none_loaded; rank_32_serving_cap_only",
        "generation_or_context_qualification": False,
    }


def _unit_in_cgroup(contents: str) -> bool:
    for line in contents.splitlines():
        parts = line.split(":", 2)
        if len(parts) == 3 and parts[0] == "0" and parts[1] == "" and parts[2].startswith("/"):
            if UNIT in Path(parts[2]).parts:
                return True
    return False


def require_parent_lease() -> None:
    if not os.environ.get("INVOCATION_ID"):
        raise RuntimeError("systemd lease invocation ID is required")
    cgroup = Path("/proc/self/cgroup").read_text()
    if not _unit_in_cgroup(cgroup):
        raise RuntimeError(f"not running inside the owned {UNIT} cgroup")


def private_directory(path: Path) -> None:
    path.mkdir(mode=0o700)
    info = path.lstat()
    if (not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or
            stat.S_IMODE(info.st_mode) != 0o700):
        raise RuntimeError(f"lab output is not private: {path}")


def prepare_artifacts() -> None:
    if ARTIFACT.resolve() != LAB / "experiments" / EXPERIMENT_ID:
        raise RuntimeError("artifact root escaped lab")
    info = ARTIFACT.lstat()  # Created first by the parent lease launcher.
    if (not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or
            stat.S_IMODE(info.st_mode) != 0o700):
        raise RuntimeError("artifact root is not a private owned directory")
    for relative in ("imports", "capture", "resident", "cache"):
        private_directory(ARTIFACT / relative)
    for relative in ("cache/huggingface", "cache/triton", "cache/torchinductor",
                     "cache/torch_extensions", "cache/cuda", "cache/vllm"):
        private_directory(ARTIFACT / relative)


def create_plan_file(data: dict) -> None:
    output = ARTIFACT / "server_config.json"
    raw = (json.dumps(data, indent=2, sort_keys=True) + "\n").encode()
    fd = os.open(output, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
    try:
        os.write(fd, raw)
        os.fsync(fd)
    finally:
        os.close(fd)


def main() -> None:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="print exact read-only plan")
    mode.add_argument("--execute", action="store_true", help="requires the parent-owned bounded systemd lease")
    args = parser.parse_args()
    if args.execute:
        require_parent_lease()
    data = plan()
    if args.dry_run:
        print(json.dumps(data, indent=2, sort_keys=True))
        return
    prepare_artifacts()
    create_plan_file(data)
    create_tmp(os.environ["INVOCATION_ID"])
    print(json.dumps({"argv": data["argv"], "artifact_root": data["artifact_root"]}), flush=True)
    os.execve(str(VLLM), data["argv"], data["environment"])


if __name__ == "__main__":
    main()
