"""Freeze and launch an isolated BF16 #129 server with unfiltered top-k."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import socket
import subprocess
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
BATCH = "base-rich-4079"
OUTPUT_ROOT = ROOT / "benchmarks/results/resum/training_collection_rich_4079_topk0_v1"
DIRECTORY = OUTPUT_ROOT / BATCH
OLD_CONFIG = (ROOT / "benchmarks/results/resum/training_collection_rich_4079"
              / BATCH / "server_config.json")
OLD_MANIFEST = OLD_CONFIG.with_name("collection_manifest.json")
OLD_CONFIG_SHA256 = "72f824317f6d0b0af775640b86c93846e23b3ceefebe31e46586bb84696bce7d"
SOURCE_FILES = ("benchmarks/run_one.py", "benchmarks/resum_context.py",
                "benchmarks/resum_collect.py", "benchmarks/resum_training.py",
                "benchmarks/patches/resum_bf16_topk0_server.py")
OVERRIDE = '{"top_k":0}'


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inventory() -> list[str]:
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,pci.bus_id,uuid,name,memory.total,driver_version",
         "--format=csv,noheader"], capture_output=True, text=True, check=True)
    return result.stdout.splitlines()


def profile() -> tuple[dict, dict]:
    old_manifest = json.loads(OLD_MANIFEST.read_text())
    if (sha(OLD_CONFIG) != OLD_CONFIG_SHA256 or
            old_manifest.get("server_config_sha256") != OLD_CONFIG_SHA256 or
            old_manifest.get("batch") != BATCH):
        raise RuntimeError("The prior #129 collection provenance changed")
    old = json.loads(OLD_CONFIG.read_text())
    argv = old["argv"]
    expected = {"gpus": "0,1,5", "vllm_version": "0.30.0",
                "model_path": str(ROOT / "models/gemma-4-31b-it"),
                "resolved_pci_bus_ids": [1, 2, 225]}
    if any(old.get(key) != value for key, value in expected.items()):
        raise RuntimeError("The frozen BF16 server profile has changed")
    if (argv[0] != str(ROOT / "benchmarks/.venv/bin/vllm") or
            argv[1:3] != ["serve", expected["model_path"]] or
            "--override-generation-config" in argv or
            "--generation-config" in argv or
            "--enable-lora" in argv):
        raise RuntimeError("The frozen BF16 argv is not the expected base profile")
    if importlib.metadata.version("vllm") != "0.30.0":
        raise RuntimeError("This plan requires vLLM 0.30.0")
    generation = json.loads((Path(expected["model_path"]) / "generation_config.json").read_text())
    if generation.get("top_k") != 64:
        raise RuntimeError("The BF16 model generation top_k baseline changed")
    current = inventory()
    rows = {int(row.split(", ")[0]): row.split(", ") for row in current}
    if any("NVIDIA GeForce RTX 5090" not in rows[index][3] for index in (0, 1, 5)):
        raise RuntimeError("Physical GPUs 0, 1, and 5 must be RTX 5090s")
    buses = [int(rows[index][1].split(":")[1], 16) for index in (0, 1, 5)]
    if buses != expected["resolved_pci_bus_ids"]:
        raise RuntimeError("Physical GPU bus mapping changed")
    config = {**old, "argv": [*argv, "--override-generation-config", OVERRIDE],
              "gpu_inventory": current}
    manifest = {
        "schema_version": 1, "purpose": "fresh #129 rich_4079 BF16 base recollection",
        "output_root": str(OUTPUT_ROOT), "batch": BATCH,
        "parent_server_config_sha256": sha(OLD_CONFIG),
        "parent_collection_manifest_sha256": sha(OLD_MANIFEST),
        "base_checkpoint_sha256": old_manifest["base_checkpoint_sha256"],
        "model_generation_config_sha256": sha(Path(expected["model_path"]) / "generation_config.json"),
        "source_sha256": {name: sha(ROOT / name) for name in SOURCE_FILES},
        "vllm_version": "0.30.0", "server_config_sha256": None,
    }
    return config, manifest


def frozen_files() -> tuple[Path, Path]:
    return DIRECTORY / "server_config.json", DIRECTORY / "launch_manifest.json"


def plan() -> None:
    config, manifest = profile()
    config_path, manifest_path = frozen_files()
    config_text = json.dumps(config, indent=2) + "\n"
    manifest["server_config_sha256"] = hashlib.sha256(config_text.encode()).hexdigest()
    manifest_text = json.dumps(manifest, indent=2) + "\n"
    if DIRECTORY.exists() and any(DIRECTORY.iterdir()):
        if (not config_path.is_file() or not manifest_path.is_file() or
                config_path.read_text() != config_text or
                manifest_path.read_text() != manifest_text):
            raise RuntimeError(f"Existing output is not this frozen plan: {DIRECTORY}")
    else:
        DIRECTORY.mkdir(parents=True, exist_ok=True)
        config_path.write_text(config_text)
        manifest_path.write_text(manifest_text)
    print(config_path)


def launch() -> None:
    config, manifest = profile()
    config_path, manifest_path = frozen_files()
    if not config_path.is_file() or not manifest_path.is_file():
        raise RuntimeError("Run plan before launch")
    recorded = json.loads(manifest_path.read_text())
    if (json.loads(config_path.read_text()) != config or
            recorded.get("server_config_sha256") != sha(config_path) or
            {key: value for key, value in recorded.items() if key != "server_config_sha256"} !=
            {key: value for key, value in manifest.items() if key != "server_config_sha256"}):
        raise RuntimeError("Frozen server configuration or source hashes changed")
    if (DIRECTORY / "server_invocation.json").exists():
        raise RuntimeError("This server plan was already launched; use a fresh output root")
    running = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid",
                              "--format=csv,noheader"], capture_output=True, text=True, check=True)
    selected = {row.split(", ")[2] for row in config["gpu_inventory"]
                if int(row.split(", ")[0]) in (0, 1, 5)}
    if any(line.split(", ")[0] in selected for line in running.stdout.splitlines()):
        raise RuntimeError("A selected RTX 5090 has a compute process")
    with socket.socket() as sock:
        if sock.connect_ex(("127.0.0.1", 8020)) == 0:
            raise RuntimeError("BF16 server port 8020 is occupied")
    env = os.environ.copy()
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "OPENAI_API_KEY",
                "ANTHROPIC_API_KEY", "VLLM_API_KEY"):
        env.pop(key, None)
    env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="0,1,5")
    (DIRECTORY / "server_invocation.json").write_text(json.dumps({
        "started_at": datetime.now(timezone.utc).isoformat(),
        "server_config_sha256": sha(config_path), "argv": config["argv"]}, indent=2) + "\n")
    os.execvpe(config["argv"][0], config["argv"], env)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "launch"))
    args = parser.parse_args()
    (plan if args.command == "plan" else launch)()
