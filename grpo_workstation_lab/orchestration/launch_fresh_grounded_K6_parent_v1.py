"""Root-only fresh TRAIN K=6; bind the current actor and policy without source edits."""
import argparse
import ast
import copy
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / "grpo_workstation_lab"
sys.path[:0] = [str(LAB / "adapters"), str(LAB / "orchestration")]
import fresh_grounded_K6_common_v1 as c
import launch_postupdate27_parallel_parent_v1 as parent

PACKET = LAB / "reports/fresh_grounded_K6_collector_v1_CPU_candidate.json"
ENTRY = LAB / "adapters/fresh_grounded_K6_group_entry_v1.py"
RUNNER = LAB / "adapters/fresh_grounded_K6_capture_runner_v1.py"


def source_pins():
    pending = [Path(__file__), ENTRY, RUNNER, LAB / "tests/test_fresh_grounded_K6_collector_v1.py"]
    found = set()
    directories = (LAB / "adapters", LAB / "orchestration", ROOT / "benchmarks")
    while pending:
        path = pending.pop().resolve()
        if path in found:
            continue
        found.add(path)
        for node in ast.walk(ast.parse(path.read_text())):
            modules = ([node.module] if isinstance(node, ast.ImportFrom) and node.module and not node.level
                       else [alias.name for alias in node.names] if isinstance(node, ast.Import) else [])
            for module in modules:
                for directory in directories:
                    candidate = directory / (module.split(".")[0] + ".py")
                    if candidate.is_file():
                        pending.append(candidate)
                        break
    found.update((LAB / "configs/evaluation_contract_v2.json", ROOT / "benchmarks/task_ids.json",
                  ROOT / "benchmarks/resum_task_splits.json", ROOT / "benchmarks/run_one.py",
                  ROOT / "benchmarks/telemetry_proxy.py", ROOT / "data/tasks.jsonl"))
    import summary_fidelity_API_projection_v1 as projection
    pins = {str(path.relative_to(ROOT)): c.sha(path) for path in sorted(found)}
    pins.update(projection.source_pins())
    return pins


def build(args, binding):
    c.require(re.fullmatch(r"[A-Z0-9]+", args.id) is not None, "Fresh uppercase lab experiment ID required")
    c.validate_binding(binding)
    number, exposed = c.train_task(args.task)
    out = LAB / "experiments" / args.id
    unit = "grpo-lab-" + args.id.lower() + ".service"
    episodes = []
    for index, seed in enumerate(range(args.seed_base, args.seed_base + 6)):
        run = out / "group" / ("attempt_%02d_seed_%d" % (index, seed))
        argv = [str(ROOT / "benchmarks/agent-env/bin/python"), str(RUNNER), "--model", c.MODEL,
            "--harness", "mini-swe-agent", "--instance", args.task, "--base-url", binding["acting"]["base_url"],
            "--output-dir", str(run), "--context", "32768", "--history-mode", "summary",
            "--max-output-tokens", "2048", "--temperature", "1", "--top-p", "1", "--seed", str(seed),
            "--max-steps", "60", "--tool-timeout-seconds", "60", "--compaction-threshold", "24576",
            "--summary-max-tokens", "2048", "--capture-training-data", "--served-model-alias", binding["policy"]["alias"],
            "--summary-model-alias", c.MODEL, "--policy-version", binding["policy"]["version"],
            "--server-config", str(Path(binding["acting"]["artifact_root"]) / "server_config.json")]
        if binding["policy"]["version"] != "base":
            argv += ["--policy-checkpoint", binding["policy"]["checkpoint"]]
        episodes.append({"attempt_index": index, "task_number": number, "instance_id": args.task,
                         "seed": seed, "output_directory": str(run), "argv": argv})
    timeout = (6 // args.parallel_attempts) * (args.episode_seconds + 180) + 300
    return {"schema_version": 1, "id": args.id, "unit": unit, "iteration": args.iteration,
        "task_number": number, "instance_id": args.task, "partition": "train",
        "legacy_development_exposure_preserved": exposed, "episodes": episodes,
        "binding": copy.deepcopy(binding), "parallel_attempts": args.parallel_attempts,
        "episode_timeout_seconds": args.episode_seconds, "retry_count": 0,
        "proposal_output_max_tokens": 2048, "rendered_memory_max_tokens": 8192,
        "combined_context_tokens": 32768, "safety_margin": 256, "optimizer_admission": False,
        "canonical_matched_policy_qualified": False, "source_model_sha256": c.MODEL_SHA256,
        "model_receipt": str(args.model_receipt.resolve()) if getattr(args, "model_receipt", None) else None,
        "resource_request": parent.request(out, ram=4 + 8 * args.parallel_attempts,
            cpu=2 + 2 * args.parallel_attempts, docker=args.parallel_attempts, timeout=timeout,
            service=binding["acting"]["unit"]),
        "command": ["/usr/bin/env", "CUDA_VISIBLE_DEVICES=", str(ROOT / "benchmarks/.venv/bin/python"),
                    str(ENTRY), "--manifest", str(out / "manifest.json")]}


def bind_live(manifest, binding_path):
    pins = {str(binding_path.relative_to(ROOT)): c.sha(binding_path)}
    for path in (ROOT / "data/snapshots" / (manifest["instance_id"] + ".tgz"),
                 ROOT / "data/sandbox/setup.py", ROOT / "benchmarks/pin_fastapi.py"):
        pins[str(path.relative_to(ROOT))] = c.sha(path)
    for name in ("acting", "summary"):
        service = manifest["binding"][name]
        service["original_service_owner"] = c.load(service["owner_path"])
        for filename in ("parent_owned_v1.json", "server_config.json", "manifest.json"):
            path = Path(service["artifact_root"]) / filename
            pins[str(path.relative_to(ROOT))] = c.sha(path)
        config = c.load(Path(service["artifact_root"]) / "server_config.json")
        argv = config["argv"]
        from urllib.parse import urlsplit
        endpoint = urlsplit(service["base_url"])
        c.require(argv[argv.index("--host") + 1] == endpoint.hostname
            and argv[argv.index("--port") + 1] == str(endpoint.port)
            and argv[argv.index("--max-model-len") + 1] == "32768",
            "Current actor endpoint and combined model ceiling must match")
        c.service_gate(manifest["binding"], name)
    receipt_path = Path(manifest["model_receipt"])
    c.require(receipt_path.is_relative_to(LAB / "reports"), "Root model receipt must be a lab report")
    receipt = c.load(receipt_path)
    stat = Path(receipt["model_path"]).stat()
    identity = {"device": stat.st_dev, "inode": stat.st_ino, "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    c.require(receipt["status"] == "pass" and receipt["sha256"] == manifest["source_model_sha256"]
        and identity == receipt["current_file_identity"]
        and Path("/proc/sys/kernel/random/boot_id").read_text().strip() == receipt["boot_id"],
        "Current unchanged full-hash model identity required")
    pins[str(receipt_path.relative_to(ROOT))] = c.sha(receipt_path)
    return pins


def apply_bounds(manifest, owner):
    unit = manifest["unit"]
    subprocess.run(["systemctl", "--user", "set-property", "--runtime", unit,
                    "MemoryMax=4294967296", "CPUQuota=200%"], check=True, capture_output=True, text=True, timeout=8)
    text = subprocess.check_output(["systemctl", "--user", "show", unit, "-p", "MemoryMax", "-p", "MemorySwapMax",
                                   "-p", "CPUQuotaPerSecUSec", "-p", "KillMode", "-p", "Restart"], text=True, timeout=8)
    props = dict(line.split("=", 1) for line in text.splitlines() if "=" in line)
    c.require(props.get("MemoryMax") == "4294967296" and props.get("MemorySwapMax") == "0"
        and props.get("CPUQuotaPerSecUSec") == "2s" and props.get("KillMode") == "control-group"
        and props.get("Restart") == "no", "Actual controller process bounds changed")
    parent.p.create(Path(manifest["resource_request"]["artifact_root"]) / "parent_episode_effective_bounds_v1.json",
        {"original_owner": owner, "actual_properties": props, "process_MemoryMax_bytes": 4294967296,
         "Docker_memory_limit_bytes": 8589934592, "Docker_slots": manifest["parallel_attempts"],
         "aggregate_RAM_reservation_GiB": manifest["resource_request"]["host_ram_peak_gib_estimate"]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--packet-sha")
    parser.add_argument("--binding", type=Path)
    parser.add_argument("--model-receipt", type=Path)
    parser.add_argument("--id", default="FRESHGROUNDEDK6ITER1")
    parser.add_argument("--iteration", type=int, choices=range(1, 7), default=1)
    parser.add_argument("--task", default="rich_4070")
    parser.add_argument("--seed-base", type=int, default=2026100400)
    parser.add_argument("--parallel-attempts", type=int, choices=(1, 2), default=2)
    parser.add_argument("--episode-seconds", type=int, choices=(1800, 2400, 3600), default=1800)
    args = parser.parse_args()
    if args.binding is None:
        c.require(not args.execute, "Root-bound actor/policy JSON is required for execute")
        print(json.dumps({"status": "CPU_dry_no_actions", "required_binding": ["acting", "summary", "policy"],
            "iteration": args.iteration, "rollouts": 6, "max_steps": 60, "parallel_attempts": args.parallel_attempts,
            "proposal_output_max_tokens": 2048, "rendered_memory_max_tokens": 8192,
            "optimizer_admission": False}))
        return
    binding_path = args.binding.resolve()
    c.require(binding_path.is_relative_to(ROOT), "Root binding file must be in this workspace")
    manifest = build(args, c.load(binding_path))
    pins = source_pins()
    if not args.execute:
        print(json.dumps({"status": "CPU_dry_no_actions", "manifest": manifest,
                          "source_count": len(pins), "optimizer_admission": False}))
        return
    packet = parent.parent.checked(PACKET, args.packet_sha or "")
    c.require(args.model_receipt is not None, "Fresh root full-hash model receipt required for execute")
    c.require(packet["CPU_checks_status"] == "pass" and packet["CUDA_initialized"] is False
              and packet["source_sha256"] == pins, "Unchanged focused CPU collector packet required")
    parent.parent.verify_pins(pins)
    pins.update(bind_live(manifest, binding_path))
    pins[str(PACKET.relative_to(ROOT))] = c.sha(PACKET)
    resources = parent.resource_preflight([manifest])
    owner = parent.launch(manifest, pins, resources, callback=lambda owned: apply_bounds(manifest, owned),
                          allowed=[manifest["command"][2:]])
    print(json.dumps({"launched_once": True, "collector_owner": owner,
        "iteration": args.iteration, "rollouts": 6, "parallel_attempts": args.parallel_attempts,
        "optimizer_admission": False}), flush=True)


if __name__ == "__main__":
    main()
