"""One parent-admitted Agentic FP8 mini-SWE integration task and verifier."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import agentic_fp8_channel_diagnostic_v1 as previous
from agentic_fp8_auto_bash_replay_v2 import replay


ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "openscience_workstation_lab/configs/agentic_fp8_block_task_v2_proposal.json"
ARTIFACT = ROOT / "openscience_workstation_lab/experiments/AGENTICFP8BLOCKTASK2"
EPISODE = ARTIFACT / "episode"
UNIT = "grpo-lab-agenticfp8blocktask2.service"
PORT = 8036
SERVER_ARGS = ["fp8_per_block" if item == "fp8_per_channel" else
               (str(PORT) if item == "8033" else item)
               for item in previous.SERVER_ARGS] + ["--linear-backend", "triton"]
SERVER_ARGS[SERVER_ARGS.index("--served-model-name") + 1] = "agentic-27b-fp8-block"
TASK_ID = "fastapi_14492"
MODEL = "agentic-27b-fp8-block"
RUNNER_PYTHON = ROOT / "benchmarks/agent-env/bin/python"
BASELINE = ROOT / "benchmarks/results/agentic-27b/mini-swe-agent/fastapi_14492/result.json"
EPISODE_DEADLINE_SECONDS = 900
SOURCE_PINS = {
    "benchmarks/.venv/lib/python3.12/site-packages/vllm/engine/arg_utils.py": "ead004ca266419cd25f54a7aefc0e20e1eb046f363b7f5cc977e14f52ee44bb1",
    "benchmarks/.venv/lib/python3.12/site-packages/vllm/config/kernel.py": "27e23c584cf862f4091858db6dc85bbc2a01f4baf9dca3f232ae6f3bac02390e",
    "benchmarks/.venv/lib/python3.12/site-packages/vllm/config/quantization.py": "acffc52f525b39a88efd656f1ed705ce3a1b758298bb0684fac7694776bc10b4",
    "benchmarks/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/quantization/online/base.py": "9444ac8c6dbf4f961e7832317b74f68622600ee7d5860b7f0a633359e1c5b4f6",
    "benchmarks/.venv/lib/python3.12/site-packages/vllm/model_executor/kernels/linear/__init__.py": "50db47e47e6e2692ba92649eb9864859406c5701100a9d00048d9bcfda3e5020",
    "benchmarks/.venv/lib/python3.12/site-packages/vllm/model_executor/kernels/linear/scaled_mm/triton.py": "d90229fecb3800f3efe0f5df211f8014034d5b8e83ee8800f22f76991f2b67fc",
    "benchmarks/.venv/lib/python3.12/site-packages/vllm/model_executor/kernels/linear/scaled_mm/marlin.py": "af9a504e9914e80bb25da0bc896df2f2dd88eb2811ed7456630f640a5ea98a04",
    "benchmarks/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py": "b80f8e6f3fff442fb880aebb3209c52f814f66490009f4ac4003de603576d10a",
    "benchmarks/.venv/lib/python3.12/site-packages/vllm/model_executor/models/qwen3_5.py": "3abeac36180df7bd1bd96b1a7c698a8f212d92c063026420cbdd16d1980e90e6",
    "openscience_workstation_lab/experiments/AGENTICFP8TASK4/episode/result.json": "a32cdf697afc3f9dd1496c037bb8a8635806e20ecfe7f3f5e3101abd07339ec2",
    "openscience_workstation_lab/experiments/AGENTICFP8TASK4/server.log": "a8538c274abf45b3a2c7da680cc4c0265569637620cf433b92abcde88ec54e15",
    "openscience_workstation_lab/reports/agentic_fp8_task4_independent_terminal_review.md": "b243128c0aa5769e8ad4f65a715f4941db14384ee664a8b54397e7de9b2e5f52",

    "openscience_workstation_lab/adapters/agentic_fp8_channel_diagnostic_v1.py": "89cecb861e5a21eb191afe005023dd744797c568b65fac5dbeb1bf5e0b14aaab",
    "openscience_workstation_lab/adapters/agentic_fp8_channel_protocol_v1.py": "cd9c964ad51cf468b2f5150743fb15d5a99c8b061606081d17d3f3a734b01f93",
    "openscience_workstation_lab/adapters/agentic_fp8_channel_probe_v1.py": "108708164dc3c49fb02d60c73e39ba9ab2f53402abe3a600817b10465dc8c04b",
    "benchmarks/.venv/bin/vllm": "39a26dab319f89f1d16c2b14d6b9df15bbef690d85473278bbfb1eda82244d09",
    "benchmarks/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/quantization/online/fp8.py": "9a85ec701ae187898af9c65a3ce17ad0c3d5d741e60eb8f8c61ef48b036ac4a6",
    "benchmarks/run_one.py": "83e442a4b69f0fd3a6e71c87d89d1321b26d5da3ab3eb3681f67a281e41d4863",
    "benchmarks/vendor/mini-swe-agent/src/minisweagent/environments/docker.py": "21d389122b008e7b743d1e640207fda0b08d9010cf6323ddd02f0742b33b96a6",
    "data/snapshots/fastapi_14492.tgz": "fa019abdb1ebb5197112f89b193c63d6989b9c2194ff4aefecd44325ac611ec1",
    "data/tasks.jsonl": "e4b3fd60f69dbc2b9213e54eeb9636db78aefe92c1d06269d73d9f5f8f3c8ad6",
    "openscience_workstation_lab/adapters/agentic_fp8_auto_bash_replay_v2.py": "48b97e8d180f5e9309ffc6ab4326067285b901f17772db20e6e174ce392c2a61",
    "openscience_workstation_lab/cohorts_v1.json": "799fdb572502a548e08a87d7415342b51588f07a3fc646c26da345cf719315e9",
    "models/agentic-27b/config.json": "0e9804c6f1769cf862cbf29cf2f492dc1718c561ea84fa7905f1ec604d02e04a",
    "models/agentic-27b/model.safetensors.index.json": "a600c6626eb1eb653a3f078ab3dd1c7a8fab2e71185c7ef3aa923a39aaa637be",
    "models/agentic-27b/chat_template.jinja": "c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041",
    "models/agentic-27b/tokenizer.json": "06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523",
    "benchmarks/vendor/mini-swe-agent/src/minisweagent/models/utils/actions_toolcall.py": "47b666412e4f838508b50009cf34c7f63fe15e9e40affc257a17c0829896526f",
    "openscience_workstation_lab/experiments/AGENTICFP8AUTOBASH1/tool_request.json": "ffa798e95957bbf10455083fbbbe76ab29f0241092f0fa8aa2244ab8467fc9fc",
    "openscience_workstation_lab/experiments/AGENTICFP8AUTOBASH1/tool_response.json": "0b3de20e1a153df955b1777445a6ef4c1f7d85ec15de33de098499ad47851ad8",
    "benchmarks/agent-env/bin/python": "0e4ca7ffd8a50025d2079a52de7d2d149bb6b28405615404ff8aae1be2298c38",
    "benchmarks/agent-env/pyvenv.cfg": "e5cf5c87522c06b2b06798df861165d6bbf5aca749954250c8770716b74d1b47",
    "benchmarks/agent-env/lib/python3.12/site-packages/litellm/__init__.py": "24b9c6feda8081a7c08646da6c7971b6fe7c5e4a4fb53262257df5c5a6a023ef",
    "benchmarks/agent-env/lib/python3.12/site-packages/litellm-1.102.1.dist-info/METADATA": "6ad989eb8fb353894cd0f313f2c90bee0ba7f025597b7daf60c5cbc99b6f7e11",
    "benchmarks/agent-env/lib/python3.12/site-packages/mini_swe_agent-2.4.6.dist-info/METADATA": "70969b38427738414d526b3662ac2323a17feb4e2ed8f75933a43ff84db9fc74",
    "benchmarks/results/agentic-27b/mini-swe-agent/fastapi_14492/result.json": "388284fa7f34874f9365355768055ea5421c9dd132e9088af1a978703da180c8",
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def runner_args() -> list[str]:
    return [str(RUNNER_PYTHON), str(ROOT / "benchmarks/run_one.py"),
            "--model", "agentic-27b", "--harness", "mini-swe-agent",
            "--instance", TASK_ID, "--base-url", f"http://127.0.0.1:{PORT}/v1",
            "--served-model-alias", MODEL, "--context", "262144",
            "--max-output-tokens", "65536", "--output-dir", str(EPISODE)]


def matched_budget(result: dict) -> bool:
    return (result.get("max_steps") is None and
            result.get("max_output_tokens_per_call") == 65536 and
            result.get("sampling") == {"temperature": None, "top_p": None,
                                       "seed": None} and
            result.get("tool_timeout_seconds") is None)


def check_installed_block_contract() -> None:
    """Source-level eligibility only; a real PP3 load must confirm coverage."""
    base = ROOT / "benchmarks/.venv/lib/python3.12/site-packages/vllm"
    shorthand = (base / "config/quantization.py").read_text()
    dispatch = (base / "model_executor/layers/quantization/online/base.py").read_text()
    online = (base / "model_executor/layers/quantization/online/fp8.py").read_text()
    registry = (base / "model_executor/kernels/linear/__init__.py").read_text()
    engine = (base / "engine/arg_utils.py").read_text()
    triton = (base / "model_executor/kernels/linear/scaled_mm/triton.py").read_text()
    qwen = (base / "model_executor/models/qwen3_5.py").read_text()
    gdn = (base / "model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py").read_text()
    required = (
        ('"fp8_per_block": QuantizationConfigArgs(', shorthand),
        ('linear=QuantSpec(weight=kFp8Static128BlockSym)', shorthand),
        ('kFp8Static128BlockSym: Fp8PerBlockOnlineLinearMethod', dispatch),
        ('class Fp8PerBlockOnlineLinearMethod(OnlineLinearBase)', online),
        ('self.weight_block_size = [128, 128]', online),
        ('TritonFp8BlockScaledMMKernel,', registry),
        ('class TritonFp8BlockScaledMMKernel(Fp8BlockScaledMMLinearKernel)', triton),
        ('kernel_group.add_argument("--linear-backend"', engine),
        ('"triton": {', registry),
        ('return filtered', registry),
        ('quant_config=quant_config', qwen),
        ('prefix=f"{prefix}.in_proj_ba"', gdn),
        ('ba_proj doesn\'t support blockwise fp8 quantization', gdn),
    )
    if any(needle not in source for needle, source in required):
        raise RuntimeError("Installed FP8-block module coverage or kernel route changed")


def check_live_block_load(log: str) -> dict:
    """Fail before task if any selected kernel or PP module departs from W8A8 block."""
    if "quantization=fp8_per_block" not in log or "quantization=fp8_per_channel" in log:
        raise RuntimeError("Engine did not declare the FP8-block representation")
    selected = re.findall(r"Selected (\w+) for Fp8PerBlockOnlineLinearMethod", log)
    legal = {"TritonFp8BlockScaledMMKernel"}
    if not selected or any(name not in legal for name in selected):
        raise RuntimeError("Dynamic FP8-block W8A8 kernel missing or unqualified")
    rows = re.findall(r"\(Worker_PP([012]) pid=\d+\).*Quantized (\d+) layers of types: ([^\n]+)", log)
    reference = (ROOT / "openscience_workstation_lab/experiments/AGENTICFP8TASK4/server.log").read_text()
    reference_rows = re.findall(
        r"\(Worker_PP([012]) pid=\d+\).*Quantized (\d+) layers of types: ([^\n]+)",
        reference,
    )
    expected = {int(rank): (int(count), summary.replace("fp8_per_channel_static",
                                                       "fp8_per_block_static"))
                for rank, count, summary in reference_rows}
    observed = {int(rank): (int(count), summary) for rank, count, summary in rows}
    if len(reference_rows) != 3 or len(expected) != 3 or len(rows) != 3 or observed != expected:
        raise RuntimeError("FP8-block PP module coverage differs from matched per-channel model")
    return {"kernels": sorted(set(selected)),
            "pp_quantized_layers": {rank: count for rank, (count, _) in observed.items()},
            "runtime_path": "W8A8_block"}


def check_runner_environment() -> dict:
    """Fail before serving if the documented runner cannot import its harness."""
    if not RUNNER_PYTHON.is_symlink() or os.readlink(RUNNER_PYTHON) != "/home/kd/anaconda3/bin/python3":
        raise RuntimeError("Agent runner interpreter link differs")
    script = (
        "import importlib, importlib.metadata as m, json, sys; "
        "a=importlib.import_module('litellm'); "
        "b=importlib.import_module('minisweagent'); "
        "print('GRPO_RUNNER_PREFLIGHT='+json.dumps({"
        "'python':sys.executable, 'litellm':m.version('litellm'), "
        "'mini_swe_agent':m.version('mini-swe-agent'), "
        "'litellm_path':a.__file__, 'mini_swe_agent_path':b.__file__}))"
    )
    result = subprocess.run([str(RUNNER_PYTHON), "-I", "-c", script],
                            cwd=ROOT, capture_output=True, text=True,
                            timeout=30, check=False)
    rows = [line.removeprefix("GRPO_RUNNER_PREFLIGHT=")
            for line in result.stdout.splitlines()
            if line.startswith("GRPO_RUNNER_PREFLIGHT=")]
    if result.returncode or len(rows) != 1:
        raise RuntimeError("Agent runner litellm/mini-SWE import preflight failed")
    try:
        found = json.loads(rows[0])
    except ValueError as exc:
        raise RuntimeError("Agent runner preflight JSON invalid") from exc
    expected = {
        "python": str(RUNNER_PYTHON), "litellm": "1.102.1",
        "mini_swe_agent": "2.4.6",
        "litellm_path": str(ROOT / "benchmarks/agent-env/lib/python3.12/site-packages/litellm/__init__.py"),
        "mini_swe_agent_path": str(ROOT / "benchmarks/vendor/mini-swe-agent/src/minisweagent/__init__.py"),
    }
    if found != expected:
        raise RuntimeError("Agent runner import identity or package version differs")
    return found


def validate(manifest: dict) -> None:
    for relative, expected in SOURCE_PINS.items():
        if digest(ROOT / relative) != expected:
            raise RuntimeError(f"Source drift: {relative}")
    check_installed_block_contract()
    check_runner_environment()
    if replay()["status"] != "auto_tool_protocol_pass":
        raise RuntimeError("Saved automatic tool protocol does not pass")
    model_root = ROOT / "models/agentic-27b"
    revision = (model_root / ".cache/huggingface/download/config.json.metadata").read_text().splitlines()[0]
    if revision != "2173ae2effcf4237ac75bb802ad150fba2e447f2":
        raise RuntimeError("Model revision differs")
    shard_names = set(json.loads((model_root / "model.safetensors.index.json").read_text())["weight_map"].values())
    if len(shard_names) != 12 or any(not (model_root / name).is_file() for name in shard_names):
        raise RuntimeError("Model shards missing")
    if any((model_root / ".cache/huggingface/download" / f"{name}.metadata").read_text().splitlines()[0]
           != revision for name in shard_names):
        raise RuntimeError("Model shard revision differs")
    cohort = json.loads((ROOT / "openscience_workstation_lab/cohorts_v1.json").read_text())
    first24 = cohort["stage_one_24"]
    task_ids = json.loads((ROOT / "benchmarks/task_ids.json").read_text())
    if len(first24) != 24 or TASK_ID not in first24 or task_ids[8] != TASK_ID:
        raise RuntimeError("Task not in frozen first-24 cohort")
    baseline = next(x for x in cohort["agentic_baseline_48"] if x["instance_id"] == TASK_ID)
    if baseline["elapsed_seconds"] != min(x["elapsed_seconds"] for x in cohort["agentic_baseline_48"] if x["instance_id"] in first24):
        raise RuntimeError("Predeclared shortest-baseline task rule differs")
    saved = json.loads(BASELINE.read_text())
    if (saved.get("status") != "complete" or saved.get("instance_id") != TASK_ID or
            saved.get("model_revision") != revision or saved.get("harness") != "mini-swe-agent" or
            saved.get("max_output_tokens_per_call") != 65536 or
            saved.get("max_steps") is not None or saved.get("sampling") is not None or
            saved.get("elapsed_seconds") != baseline["elapsed_seconds"]):
        raise RuntimeError("Frozen BF16 comparison budget differs")
    if manifest.get("id") != "AGENTICFP8BLOCKTASK2" or manifest.get("status") != "candidate_pending_independent_review" or manifest.get("admission") != "candidate_pending_independent_review":
        # Activation may only change these two fields after parent admission.
        if (manifest.get("id"), manifest.get("status"), manifest.get("admission")) != (
                "AGENTICFP8BLOCKTASK2", "approved_for_one_bounded_task", "approved_after_independent_review"):
            raise RuntimeError("Task manifest admission differs")
    if (manifest.get("command") != [sys.executable, str(Path(__file__).resolve()), "--execute"] or
            manifest.get("server_argv") != SERVER_ARGS or
            manifest.get("runner_argv") != runner_args() or
            manifest.get("representation") !=
                "online_fp8_per_block_e4m3_128x128_weight_dynamic_1x128_activation_from_local_bf16_no_stored_size_reduction" or
            manifest.get("task4_comparator") !=
                "openscience_workstation_lab/experiments/AGENTICFP8TASK4/episode/result.json" or
            manifest.get("task_id") != TASK_ID or
            manifest.get("seed") is not None or
            manifest.get("episode_deadline_seconds") != EPISODE_DEADLINE_SECONDS or
            manifest.get("matched_baseline_sha256") != SOURCE_PINS[
                "benchmarks/results/agentic-27b/mini-swe-agent/fastapi_14492/result.json"]):
        raise RuntimeError("Task manifest command or controls differ")
    req = manifest.get("resource_request") or {}
    if req != {"artifact_root": str(ARTIFACT), "physical_gpu_indices": [2, 3, 4],
               "gpu_uuids": previous.prior.base.GPU_UUIDS, "ports": [PORT],
               "cpu_threads": 8, "host_ram_peak_gib_estimate": 64,
               "host_ram_reserve_gib": 32, "docker_slots": 1,
               "disk_free_min_gib": 100, "disk_output_quota_gib": 4,
               "per_gpu_peak_vram_gib_estimate": 21.5, "per_gpu_reserve_gib": 2,
               "timeout_seconds": 1500, "timeout_stop_seconds": 90}:
        raise RuntimeError("Task resource request differs")


def reviewed(manifest: dict) -> None:
    if manifest.get("admission") != "approved_after_independent_review":
        raise RuntimeError("Independent task review pending")
    review = manifest.get("independent_review") or {}
    path = Path(review.get("artifact_path", ""))
    if (review.get("decision") != "approved" or not path.is_file() or
            not path.resolve().is_relative_to(ROOT / "openscience_workstation_lab/reports") or
            digest(path) != review.get("artifact_sha256") or
            "APPROVED_AGENTICFP8BLOCKTASK2" not in path.read_text()):
        raise RuntimeError("Independent review artifact absent or changed")


def owned_lease() -> None:
    state = json.loads(previous.prior.base.STATE.read_text())
    matches = [x for x in state["active_lab_jobs"] if x["id"] == "AGENTICFP8BLOCKTASK2"]
    if (len(matches) != 1 or matches[0]["unit"] != UNIT or
            matches[0]["gpu_uuids"] != previous.prior.base.GPU_UUIDS or
            matches[0]["ports"] != [PORT] or matches[0]["docker_slots"] != 1):
        raise RuntimeError("Exact task GPU/Docker lease not active")


def owned_containers() -> dict[str, dict]:
    ids = subprocess.run(["docker", "ps", "-aq", "--no-trunc"], text=True,
                         capture_output=True, check=True).stdout.splitlines()
    owned = {}
    if not ids:
        return owned
    for container_id in ids:
        inspected = subprocess.run(["docker", "inspect", container_id], text=True,
                                   capture_output=True, check=False)
        if inspected.returncode:
            # mini-SWE stops its container asynchronously; disappearance between
            # `ps` and `inspect` is a normal cleanup race.
            if "No such object" in inspected.stderr:
                continue
            raise RuntimeError(f"Docker inspect failed: {inspected.stderr[-500:]}")
        entry = json.loads(inspected.stdout)[0]
        sources = [Path(mount.get("Source", "")).resolve() for mount in entry.get("Mounts", [])
                   if mount.get("Type") == "bind"]
        if any(source == EPISODE or source.is_relative_to(EPISODE) for source in sources):
            if (entry.get("Config", {}).get("Image") != "gemma-swe-sandbox:public" or
                    not (entry.get("Name", "").startswith("/minisweagent-") or
                         entry.get("Name", "").startswith("/verify-"))):
                raise RuntimeError("Container with episode bind has unexpected image/name")
            owned[entry["Id"]] = {"name": entry["Name"], "image": entry["Config"]["Image"],
                                  "bind_sources": [str(source) for source in sources]}
    return owned


def cleanup_containers(receipt: dict, known_before: set[str]) -> None:
    seen = owned_containers()
    unexpected = set(seen) & known_before
    if unexpected:
        raise RuntimeError(f"Preexisting container unexpectedly owned: {sorted(unexpected)}")
    receipt["owned_container_ids"] = sorted(seen)
    for container_id in seen:
        result = subprocess.run(["docker", "rm", "-f", container_id], text=True,
                                capture_output=True, timeout=60, check=False)
        if result.returncode and container_id in owned_containers():
            raise RuntimeError(f"Owned container cleanup failed: {container_id}: {result.stderr[-500:]}")
    remaining = owned_containers()
    receipt["remaining_owned_container_ids"] = sorted(remaining)
    if remaining:
        raise RuntimeError("Owned Docker containers remain")


def execute(manifest: dict) -> None:
    validate(manifest)
    reviewed(manifest)
    ARTIFACT.mkdir(exist_ok=True)
    if (ARTIFACT / "receipt.json").exists() or EPISODE.exists() or (ARTIFACT / "server.log").exists():
        raise RuntimeError("One-shot task artifact already exists")
    receipt = {"status": "prelaunch", "started_utc": utc(),
               "manifest_sha256": digest(MANIFEST), "source_sha256": SOURCE_PINS,
               "protocol_replay": replay(), "runner_argv": runner_args()}
    server = runner = None
    monitor_thread = None
    stop = threading.Event()
    faults: list[str] = []
    started = time.monotonic()
    known_before: set[str] = set()
    old_term = signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(RuntimeError("SIGTERM")))
    try:
        deadline = time.monotonic() + 30
        while True:
            try:
                owned_lease()
                break
            except RuntimeError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(.2)
        known_before = set(owned_containers())
        if known_before:
            raise RuntimeError("Episode directory has a preexisting container")
        if any(int(row["free_mib"]) < int((21.5 + 2) * 1024) for row in previous.prior.base.gpu_rows()):
            raise RuntimeError("Selected GPU headroom below block estimate plus reserve")
        cgroup = subprocess.run(["systemctl", "--user", "show", UNIT,
                                 "-p", "ControlGroup", "--value"], text=True,
                                capture_output=True, check=True).stdout.strip()
        swap_path = Path("/sys/fs/cgroup") / cgroup.lstrip("/") / "memory.swap.current"
        if not cgroup.startswith("/user.slice/") or not swap_path.is_file():
            raise RuntimeError("Owned unit swap counter unavailable")
        env = os.environ.copy()
        env.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="2,3,4",
                   HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", GRPO_LAB_BOUNDED_DOCKER="1")
        with (ARTIFACT / "server.log").open("x") as log:
            server = subprocess.Popen(SERVER_ARGS, cwd=ROOT, env=env, stdout=log,
                                      stderr=subprocess.STDOUT, start_new_session=True)
        receipt.update(status="server_starting", server_pid=server.pid, server_argv=SERVER_ARGS)
        monitor_thread = threading.Thread(target=previous.prior.monitor,
            args=(server, stop, faults, ARTIFACT / "telemetry.jsonl", ARTIFACT / "server.log",
                  swap_path, started), daemon=True)
        monitor_thread.start()
        deadline = time.monotonic() + 300
        while time.monotonic() < deadline:
            if faults or server.poll() is not None:
                raise RuntimeError("Server exited or resource monitor failed during readiness")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=2) as response:
                    if any(x.get("id") == MODEL for x in json.load(response).get("data", [])):
                        break
            except (OSError, ValueError):
                pass
            time.sleep(1)
        else:
            raise TimeoutError("300-second server readiness deadline")
        if faults or int(swap_path.read_text().strip()):
            raise RuntimeError("Resource gate failed before task")
        receipt["block_runtime"] = check_live_block_load(
            (ARTIFACT / "server.log").read_text())
        EPISODE.mkdir()
        with (ARTIFACT / "runner.log").open("x") as log:
            runner = subprocess.Popen(runner_args(), cwd=ROOT, env=env, stdout=log,
                                      stderr=subprocess.STDOUT, start_new_session=True)
        receipt.update(status="task_running", task_started_utc=utc(), runner_pid=runner.pid)
        task_deadline = time.monotonic() + EPISODE_DEADLINE_SECONDS
        while runner.poll() is None:
            if faults or server.poll() is not None:
                raise RuntimeError("Resource or server failure during task")
            if time.monotonic() >= task_deadline:
                raise TimeoutError("900-second episode deadline")
            time.sleep(1)
        receipt["runner_exit_code"] = runner.returncode
        result_path = EPISODE / "result.json"
        if not result_path.is_file():
            raise RuntimeError("Existing runner wrote no result.json")
        result = json.loads(result_path.read_text())
        receipt["task_result"] = {key: result.get(key) for key in
            ("status", "instance_id", "model", "served_model_alias", "harness",
             "model_revision", "harness_version", "grader_version", "grader_image_id",
             "max_steps", "max_output_tokens_per_call", "sampling", "tool_timeout_seconds",
             "model_calls",
             "elapsed_seconds", "verification", "error_type", "error")}
        if (runner.returncode != 0 or result.get("status") != "complete" or
                result.get("instance_id") != TASK_ID or result.get("model") != "agentic-27b" or
                result.get("served_model_alias") != MODEL or
                result.get("model_revision") != "2173ae2effcf4237ac75bb802ad150fba2e447f2" or
                result.get("harness") != "mini-swe-agent" or
                not isinstance((result.get("verification") or {}).get("resolved"), bool)):
            raise RuntimeError("Runner failed or did not complete canonical task")
        if not matched_budget(result):
            raise RuntimeError("Completed runner did not use frozen matched budget")
        if faults or int(swap_path.read_text().strip()):
            raise RuntimeError("Resource failure after task")
        receipt["status"] = "task_and_verifier_complete"
    except BaseException as exc:
        receipt.update(status="failed", error=repr(exc))
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        stop.set()
        for process in (runner, server):
            if process and process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                    process.wait(timeout=12)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=5)
        if monitor_thread:
            monitor_thread.join(timeout=5)
            if monitor_thread.is_alive():
                receipt.update(status="failed", monitor_cleanup_state="unresolved")
        try:
            cleanup_containers(receipt, known_before)
            receipt["cleanup_state"] = "owned_containers_removed"
        except BaseException as exc:
            receipt.update(status="failed", cleanup_state="unresolved", cleanup_error=repr(exc))
        receipt["monitor_faults"] = faults
        receipt["finished_utc"] = utc()
        receipt["elapsed_seconds"] = time.monotonic() - started
        (ARTIFACT / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
        signal.signal(signal.SIGTERM, old_term)
    if receipt["status"] != "task_and_verifier_complete":
        raise RuntimeError(receipt.get("error", receipt.get("cleanup_error", "Task failed")))


def main() -> None:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    manifest = json.loads(MANIFEST.read_text())
    validate(manifest)
    if args.execute:
        execute(manifest)
    else:
        print(json.dumps({"admission": manifest["admission"], "task_id": TASK_ID,
                          "runner_argv": runner_args(), "server_argv": SERVER_ARGS,
                          "resource_request": manifest["resource_request"]}, indent=2))


if __name__ == "__main__":
    main()
