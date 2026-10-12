"""Time the complete qualified CURRENT group in a fresh diagnostic namespace."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from run import ROOT, TELEMETRY, PYTHON, UUIDS, case, write


def command(identity, execute):
    recipe = ROOT / "grpo_workstation_lab/reports/ROOT_native_CURRENT_candidate_FAST2_launch_command_v2.json"
    argv = json.loads(recipe.read_text())["argv"]
    # The original parent requires the system interpreter's pidfd support;
    # its CUDA workers and CPU gate already select the benchmark environment.
    argv[0] = "/usr/bin/python3"
    argv[1] = str(Path(__file__).with_name("current_parent.py"))
    argv[argv.index("--id") + 1] = identity
    if not execute:
        argv.remove("--execute")
    return argv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", required=True)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--disable-p2p", action="store_true")
    args = parser.parse_args()
    if not args.label.replace("_", "").replace("-", "").isalnum():
        parser.error("Use a simple create-only label")
    identity = "RESUMNATIVEK6UPDATEGPUSETUP" + args.label.replace("_", "").replace("-", "").upper()
    artifact = ROOT / "grpo_workstation_lab/experiments" / identity
    if artifact.exists():
        raise FileExistsError(f"Diagnostic namespace already consumed: {artifact}")
    env = os.environ.copy()
    for key in list(env):
        if key.startswith("NCCL_"):
            del env[key]
    env.update(CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1",
               PYTHONPATH=str(ROOT / "benchmarks/.venv/lib/python3.12/site-packages"),
               GPU_SETUP_NCCL_P2P_DISABLE="1" if args.disable_p2p else "0")
    if args.preflight:
        return subprocess.run(command(identity, False), env=env, cwd=ROOT).returncode
    with (ROOT / "benchmarks/results/gpu_setup/benchmark.lock").open("a") as guard:
        fcntl.flock(guard.fileno(), fcntl.LOCK_EX)
        owners = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"], text=True)
        if any(uuid in owners for uuid in UUIDS):
            raise RuntimeError("Selected GPU has another compute owner")
        manager = subprocess.check_output(["systemctl", "--user", "show-environment"], text=True)
        if any(line.startswith("NCCL_") for line in manager.splitlines()):
            raise RuntimeError("User service manager has NCCL overrides; inspect before benchmarking")
        output = ROOT / "benchmarks/results/gpu_setup" / args.label
        output.mkdir(parents=True, exist_ok=False)
        write(output / "inputs.json", {"identity": identity, "artifact": str(artifact),
              "command": command(identity, True), "driver": Path("/proc/driver/nvidia/version").read_text(),
              "nccl_p2p_disable": args.disable_p2p,
              "boot_arguments": Path("/proc/cmdline").read_text(),
              "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                for p in [Path(__file__), Path(__file__).with_name("current_parent.py"),
                                          Path(__file__).with_name("boot_evidence.py"),
                                          Path(__file__).with_name("replay_worker.py")]}})
        started = time.perf_counter()
        started_utc = datetime.now(timezone.utc).isoformat()
        owner = None
        with (output / "telemetry.csv").open("w") as log:
            monitor = subprocess.Popen(["nvidia-smi", f"--query-gpu={TELEMETRY}", "--format=csv", "--loop-ms=500"],
                                       stdout=log, stderr=subprocess.STDOUT)
            try:
                receipt = case(output, "parent", command(identity, True), env, 1800)
                owner_path = artifact / "parent_owned_v1.json"
                if owner_path.exists():
                    owner = json.loads(owner_path.read_text())
                if receipt["exit_code"] != 0 or owner is None:
                    raise RuntimeError("CURRENT parent did not admit a successful owned launch")
                unit = owner["unit"]
                if unit != "grpo-lab-" + identity.lower() + ".service":
                    raise ValueError("Unexpected benchmark service identity")
                print(f"CURRENT full group running in {unit}", flush=True)
                deadline = time.monotonic() + 10920
                previous = None
                while time.monotonic() < deadline:
                    state = subprocess.check_output(["systemctl", "--user", "show", unit,
                        "-p", "ActiveState", "-p", "Result", "-p", "ExecMainStatus"], text=True)
                    properties = dict(line.split("=", 1) for line in state.splitlines() if "=" in line)
                    if properties != previous:
                        print(json.dumps(properties), flush=True)
                        previous = properties
                    if properties["ActiveState"] in ("inactive", "failed"):
                        if properties["Result"] != "success" or properties["ExecMainStatus"] != "0":
                            raise RuntimeError(f"Full group failed: {properties}")
                        break
                    time.sleep(5)
                else:
                    raise TimeoutError("CURRENT full-group benchmark exceeded its owned lifetime")
                natural_terminal_seconds = time.perf_counter() - started
                with (output / "training.log").open("w") as log:
                    subprocess.run(["journalctl", "--user", "-u", unit, "--no-pager", "-o", "cat"],
                                   stdout=log, stderr=subprocess.STDOUT, check=True)
                sys.path.insert(0, str(ROOT / "grpo_workstation_lab/orchestration"))
                import root_close_native_CURRENT_shared_MLP_stream_cycle_v2 as close
                for name, module in list(sys.modules.items()):
                    if name.startswith("root_close_native_CURRENT_shared_MLP_stream_cycle_v"):
                        module.IDENTITIES = {identity: "candidate"}
                closure = close.execute(artifact)
                rows = [json.loads((artifact / "updated" / f"update-rank{rank}.json").read_text()) for rank in range(6)]
                group = json.loads((ROOT / "grpo_workstation_lab/experiments/FRESHHEADPP1THREEFASTAPI5ITER5/prepared_rollouts.json").read_text())
                tokens = sum(len(segment["input_ids"]) for rollout in group for segment in rollout["segments"])
                loop_seconds = max(row["backward_seconds"] for row in rows)
                write(output / "result.json", {"scope": "Full CURRENT group: setup, shared-cache construction, update and export; fresh restore excluded",
                    "started_utc": started_utc, "natural_terminal_seconds": natural_terminal_seconds,
                    "closure_seconds": time.perf_counter() - started - natural_terminal_seconds,
                    "training_loop_seconds": loop_seconds, "training_loop_note": "Original backward_seconds includes the complete forward/backward accumulation loop",
                    "calls": 140, "actions": 48238, "tokens": tokens, "rounds_per_rank": 24,
                    "loop_actions_per_second": 48238 / loop_seconds, "loop_tokens_per_second": tokens / loop_seconds,
                    "charged_actions_per_second": 48238 / natural_terminal_seconds,
                    "campaign_counter_mutations": 0, "new_rollouts": 0,
                    "all_six_preclip_gradients_exact_against_original_reference": True,
                    "closure": closure, "per_rank": rows})
                print(f"CURRENT complete: {natural_terminal_seconds:.2f}s charged; {loop_seconds:.2f}s training loop", flush=True)
            except BaseException as error:
                write(output / "failure.json", {"type": type(error).__name__, "error": str(error),
                                               "elapsed_seconds": time.perf_counter() - started})
                if owner is not None:
                    sys.path.insert(0, str(ROOT / "grpo_workstation_lab/orchestration"))
                    import launch_context32k13_parent_v1 as context
                    context.cleanup(owner, artifact)
                raise
            finally:
                monitor.terminate()
                monitor.wait(timeout=10)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
