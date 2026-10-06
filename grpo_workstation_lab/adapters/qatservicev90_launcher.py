"""Lab-scoped, pinned direct vLLM launcher for one V6 evaluation service.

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

from qatservicev90_tmp import TMP, check_tmp_path, create_tmp


ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / "grpo_workstation_lab"
EXPERIMENT_ID = "QATSERVICEV90"
UNIT = "grpo-lab-qatservicev90.service"
ARTIFACT = LAB / "experiments" / EXPERIMENT_ID
MODEL = ROOT / "models/gemma-4-31b-it-qat-w4a16-ct"
VLLM = ROOT / "benchmarks/.venv/bin/vllm"
SITE = LAB / "adapters/qatservicev90_activation_site"
ADAPTERS = LAB / "adapters"
PREFLIGHT = ARTIFACT / "model_full_hash_preflight.json"

# The 23-GB weight hash was previously recorded in inventory. This launcher
# checks its file identity and size, but does not claim a fresh full-file hash.
WEIGHT_SIZE = 23_265_352_448
WEIGHT_SHA256_RECORDED = "1b9b1d622a93f02c0d33f98e502f233b5d707443af6ddc464ed0bf5498506c20"
PINNED_SHA256 = {
    "benchmarks/.venv/lib/python3.12/site-packages/vllm/engine/arg_utils.py": "ead004ca266419cd25f54a7aefc0e20e1eb046f363b7f5cc977e14f52ee44bb1",
    "benchmarks/.venv/lib/python3.12/site-packages/vllm/v1/executor/multiproc_executor.py": "3ed0149a8a8e1550c4f062af40e645d1b734e70f99981bc5bf15f0360507648a",
    "benchmarks/.venv/lib/python3.12/site-packages/vllm/config/parallel.py": "f012ace89e3fb730a467f729f602679bc145c49f0d10721811c9d818570e7b2b",
    "benchmarks/.venv/lib/python3.12/site-packages/vllm/config/scheduler.py": "822179da62be4bca0619c8590082ae09123f5c4415f9cc2037be673748239edb",
    "benchmarks/.venv/lib/python3.12/site-packages/vllm/config/vllm.py": "956b812e5a719bcbfa3a3958801361b38b9c928c96b8c073311bbb96376dfb7a",
    "grpo_workstation_lab/adapters/vllm30_v2_natural4_warmup_v1.py": "714adcd90c033d205a71e7967b7a50ba693f6691fabdb51338602c079f4f219a",
    "grpo_workstation_lab/adapters/vllm30_v2_natural4_boot_clock_v1.py": "a88fe3af517289800f51e842459b052fb831df6d5250170481184eb33c053771",
    "benchmarks/.venv/lib/python3.12/site-packages/vllm/v1/worker/gpu/warmup.py": "423ac32d58fe008c228cfa223e4fcebfcf87e3463a9dbdf80a083c0578d73723",
    "benchmarks/.venv/lib/python3.12/site-packages/vllm/sampling_params.py": "f21efc98bf8ce8aab88eb67adb4207285e509a167d976e14d3e2e8282e024bea",
    "benchmarks/.venv/lib/python3.12/site-packages/vllm/entrypoints/serve/tokenize/api_router.py": "dac2a4d0cd6076d50b568f3bae65dea0c6a65547fda073217a7dab9a1e2d8ccc",
    "grpo_workstation_lab/adapters/qatservicev90_tmp.py": "e93f28323d28263d30adb4a615b51802d1b30461814b46df306cad77759e2da4",
    "grpo_workstation_lab/adapters/qatservicev90_activation_site/sitecustomize.py": "40240cc54410b79c2dd22688ea2b04f0db1e1645149ecbc881db8260d1b8827a",
    "benchmarks/.venv/lib/python3.12/site-packages/vllm/utils/network_utils.py": "383648e9374a6f2304fec91bd6a54aeb0301c009e69c267bcdc4dfbed38e20e9",
    "benchmarks/.venv/lib/python3.12/site-packages/vllm/envs.py": "fbd370b2f56ff798d373e85705c9e044ccae893ef974f2800eec4ef6f2b4fb7f",
    "benchmarks/.venv/lib/python3.12/site-packages/vllm/model_executor/models/gemma4_mm.py": "ee77a4f9884524e35219e8230a65f73eef675f2a23540cb267a25bf7029ea9b7",
    "grpo_workstation_lab/experiments/QATSERVICEV90/model_full_hash_preflight.json": "2a3e795434b216f38cca81338d919b850ef934d5fa9b1bafd6ff9b36747b2045",
    "grpo_workstation_lab/experiments/QATSERVICEV90/parent_full_hash_recheck.json": "ef745b9b0cca140618f1985cbb46c840ceb8ebbd9221df49073f51049ca82cef",
    "models/gemma-4-31b-it-qat-w4a16-ct/config.json": "b100d85e571c25b688e82919d819253063a1defb0e6cee3b9b1c1fbad99bd0c2",
    "models/gemma-4-31b-it-qat-w4a16-ct/generation_config.json": "70110aa886fa7ee25ce47346d102dd29ca5f967500490b4362fc72068e1db70a",
    "models/gemma-4-31b-it-qat-w4a16-ct/processor_config.json": "32bdf45d2ad4cc29a0822ddd157a182de76644f0419a6228d151495256e9813c",
    "models/gemma-4-31b-it-qat-w4a16-ct/tokenizer.json": "cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f",
    "models/gemma-4-31b-it-qat-w4a16-ct/tokenizer_config.json": "a284d1243b62be31faa9c13e1c28cece940c4abaa7bd9ad87b94f61b40687200",
    "models/gemma-4-31b-it-qat-w4a16-ct/chat_template.jinja": "94899c0f917d93f6fe81c95744d1e8ddab2d21d39228d2e4aec1fb2a25bff413",
    "grpo_workstation_lab/inventory/model_safetensors.sha256": "b54f68f84e4c56674d8e1aca62803a4b907fa0f3ffb7ce3430f67a8624930510",
    "benchmarks/.venv/bin/vllm": "39a26dab319f89f1d16c2b14d6b9df15bbef690d85473278bbfb1eda82244d09",
    "grpo_workstation_lab/adapters/vllm30_v2_activation_v5.py": "83882b89ea99a21f9aefc3abb5738b95868de670588d184368c6ae8b733f0503",
    "grpo_workstation_lab/adapters/vllm30_v2_activation_site_v5/sitecustomize.py": "da52fcd85f3b37d4531eef434c35aafabbdf7fa2223bea682e7bbcd2719537f5",
    "grpo_workstation_lab/adapters/vllm30_v2_capture_patch_v1.py": "f12b7924e3789ef7390ac83e1d39f04e0eda7857e9cc1902292afcab4ad71a30",
    "grpo_workstation_lab/adapters/vllm30_v2_capture_tap_v2.py": "f4430d6c71cbd03272a130c8fee74258c504c6771a489747587f1d050ff43988",
    "grpo_workstation_lab/adapters/vllm30_v2_resident_identity_32k_v1.py": "001d9c19ce686d20eadb489288a10223bd85eb3065fc18e74a0208862ca59da8",
    "grpo_workstation_lab/adapters/vllm30_v2_resident_identity_v3.py": "ce8ad151fb169c0391546aec1d16ec743c935138f8323512ec4b0d7dd8c6fcbc",
    "grpo_workstation_lab/adapters/vllm30_v2_resident_hook_v5.py": "f598b761290543a55625e6b0cd176fc44ad9d1d73c1a15bb6b63265ed1e9d888",
    "grpo_workstation_lab/adapters/vllm30_v2_natural4_patch_v5.py": "24dab2183d131dfddc7b69b3e57d295944e86d3adc595d8a20b85503c4d5d5d8",
    "grpo_workstation_lab/adapters/vllm30_capture_tap_v1.py": "e3697eece282ed8a27b8b4f10de703043b494a5f20869c48631110f1347e73f0",
    "grpo_workstation_lab/adapters/live_sampler_binding_v1.py": "c618f4b02161ba1c5014b3c06cd0b50cf94e3afa5c024ee74a7a1474470c993d",
    "grpo_workstation_lab/adapters/vllm30_v2_capture_staged_v5/vllm/v1/worker/gpu/model_runner.py": "84d58f2755efd8d81a76a3b60482541661a6facb75ce73e278173136e05b41dc",
    "grpo_workstation_lab/adapters/vllm30_v2_capture_staged_v5/vllm/v1/engine/output_processor.py": "18bf47afbca4ab7f89a7465b69c57b0199a49b1302389e56a57db1e4b326f259",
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
    fresh = json.loads((ARTIFACT / "parent_full_hash_recheck.json").read_text())
    if (fresh.get("command") !=
            "sha256sum models/gemma-4-31b-it-qat-w4a16-ct/model.safetensors"
            or fresh.get("exit_code") != 0
            or fresh.get("sha256") != WEIGHT_SHA256_RECORDED
            or any(fresh.get(key) != value for key, value in expected.items()
                   if key in {"device", "inode", "size_bytes", "mtime_ns", "path", "sha256"})):
        raise RuntimeError("fresh parent full-model hash receipt differs")
    return row


def argv() -> list[str]:
    # Mirrors the archived APV3SERVE0 zero-adapter PP3 server, without the
    # shared-write benchmarks/serve_model.py wrapper.
    return [
        str(VLLM), "serve", str(MODEL),
        "--served-model-name", "gemma-4-31b-it-qat-w4a16-ct",
        "--host", "127.0.0.1", "--port", "8023",
        "--pipeline-parallel-size", "3", "--max-model-len", "32768",
        "--gpu-memory-utilization", "0.75", "--max-num-seqs", "1",
        "--enable-prefix-caching", "--enable-auto-tool-choice",
        "--tool-call-parser", "gemma4", "--reasoning-parser", "gemma4",
        "--default-chat-template-kwargs", '{"enable_thinking": true}',
        "--language-model-only", "--enable-lora", "--max-lora-rank", "32",
        "--logprobs-mode", "raw_logprobs", "--no-async-scheduling",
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
        "GRPO_LAB_QATSERVICEV90_ACTIVATION_CAPTURE_DIR": str(ARTIFACT / "capture"),
        "GRPO_LAB_V2_IMPORT_DIR": str(ARTIFACT / "imports"),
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
            "grpo_workstation_lab/experiments/QATSERVICEV90/model_full_hash_preflight.json"],
        "model_full_hash_preflight_identity": {
            key: preflight[key] for key in ("device", "inode", "size_bytes", "mtime_ns")},
        "model_weight_size_bytes_checked": WEIGHT_SIZE,
        "short_private_tmpdir": str(TMP),
        "max_zmq_socket_path_bytes": len(os.fsencode(str(TMP))) + 1 + 64,
        "context_total_configured_tokens": 32768,
        "input_ceiling_tokens": 32768,
        "output_ceiling_tokens": 32768,
        "combined_input_reasoning_output_ceiling_tokens": 32768,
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
