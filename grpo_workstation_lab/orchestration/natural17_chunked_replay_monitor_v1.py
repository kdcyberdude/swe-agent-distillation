"""Thin copy of the frozen monitor's function bindings, with chunked receipts."""

import argparse
import json
import math
import os
from pathlib import Path
import re
import sys
from types import FunctionType

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / "grpo_workstation_lab"
sys.path.insert(0, str(LAB / "adapters"))
import natural17_chunked_replay_v1 as candidate
import natural17_bf16_false_monitor_v1 as prior

OUT, UNIT = candidate.OUT, candidate.UNIT
PLAN = OUT / "external_controls_plan.json"


def check_plan():
    manifest = json.loads(candidate.MANIFEST.read_text())
    plan = json.loads(PLAN.read_text())
    if (plan.get("schema_version") != 1 or plan.get("unit") != UNIT or
            plan.get("manifest_sha256") != candidate.replay.file_sha(candidate.MANIFEST) or
            plan.get("monitor_sha256") != candidate.replay.file_sha(Path(__file__)) or
            plan.get("sample_source_sha256") != candidate.replay.file_sha(LAB / "orchestration/sample_resource.py") or
            plan.get("lease_source_sha256") != candidate.replay.file_sha(LAB / "orchestration/lease_run.py") or
            (plan.get("hard_cap_seconds"), plan.get("load_no_progress_seconds"),
             plan.get("forward_no_progress_seconds"), plan.get("sample_interval_seconds")) != (900, 600, 120, 5) or
            plan.get("gpu_lease_command") != ["/usr/bin/python3", str(LAB / "orchestration/lease_run.py"), str(candidate.MANIFEST)] or
            plan.get("score_labels") != list(candidate.LABELS)):
        raise RuntimeError("Frozen chunked external controls differ")
    candidate.validate_sources(manifest)
    return plan, manifest


def returned_owner(ns, manifest, plan, current=None):
    out = ns["OUT"]
    launch_path, lease_path = out / "launch.json", out / "lease_invocation.json"
    launch, outer = json.loads(launch_path.read_text()), json.loads(lease_path.read_text())
    match = re.fullmatch(r"Running as unit: " + re.escape(UNIT) +
                        r"; invocation ID: ([0-9a-f]{32})\n", launch.get("stderr", ""))
    snapshot = launch.get("source_sha256", {})
    source_names = ("grpo_workstation_lab/orchestration/natural17_chunked_replay_exec_v1.py",
                    "grpo_workstation_lab/adapters/natural17_chunked_replay_v1.py",
                    "grpo_workstation_lab/adapters/qat_chunked_replay_binding_v2.py",
                    "grpo_workstation_lab/adapters/qat_chunked_activations_policy_v1.py",
                    "grpo_workstation_lab/adapters/qat_chunked_qv_policy_v1.py",
                    "grpo_workstation_lab/adapters/gemma_tiled_efficient_training_v1.py")
    if (launch.get("returncode") != 0 or launch.get("stdout") != "" or match is None or
            launch.get("argv") != ns["systemd_command"](manifest) or
            any(snapshot.get(name) != manifest["code_sha256"][name] for name in source_names) or
            snapshot.get(str(candidate.MANIFEST.relative_to(ROOT))) != candidate.replay.file_sha(candidate.MANIFEST) or
            outer.get("returncode") != 0 or outer.get("argv") != plan["gpu_lease_command"]):
        raise RuntimeError("Returned launcher/source/outer lease identity unresolved")
    lease = json.loads(outer["stdout"].strip())
    pid = int(lease["main_pid_at_launch"])
    if (lease.get("id") != candidate.RUN_ID or lease.get("unit") != UNIT or
            lease.get("gpu_uuids") != candidate.replay.UUIDS or lease.get("artifact_root") != str(out) or
            lease.get("timeout_seconds") != 900 or pid <= 1):
        raise RuntimeError("Returned lease differs from chunked replay")
    row = ns["properties"]() if current is None else current
    invocation, cgroup = match.group(1), row.get("ControlGroup", "")
    if (row.get("ActiveState") != "active" or row.get("InvocationID") != invocation or
            row.get("MainPID") != str(pid) or UNIT not in Path(cgroup).parts):
        raise RuntimeError("Returned invocation differs from current same-name unit")
    start_path, starts = out / "main_start.json", []
    for attempt in range(20):
        if start_path.is_file():
            starts = ns["unit_start_events"]()
            if len(starts) == 1 and starts[0].get("__CURSOR"):
                break
        if attempt < 19:
            ns["time"].sleep(.25)
            observed = ns["properties"]()
            if any(observed.get(key) != row.get(key) for key in
                   ("ActiveState", "InvocationID", "MainPID", "ControlGroup")):
                raise RuntimeError("Original invocation changed while awaiting start proof")
    if not start_path.is_file():
        raise RuntimeError("Exact main-process start receipt unavailable")
    start = json.loads(start_path.read_text())
    if (start.get("invocation_id") != invocation or start.get("main_pid") != pid or
            type(start.get("main_pid_start_ticks")) is not int or start["main_pid_start_ticks"] <= 0 or
            cgroup not in start.get("cgroup_text", "") or
            start.get("manifest_sha256") != candidate.replay.file_sha(candidate.MANIFEST) or
            len(starts) != 1 or not starts[0].get("__CURSOR")):
        raise RuntimeError("Original main-process/journal start proof differs")
    for name, expected in manifest["code_sha256"].items():
        path = out / "runtime_code_snapshot" / name
        if not path.is_file() or candidate.replay.file_sha(path) != expected:
            raise RuntimeError("Complete runtime source snapshot missing or changed")
    return {"unit": UNIT, "invocation_id": invocation, "main_pid": pid,
            "control_group": cgroup, "unit_start_cursor": starts[0]["__CURSOR"],
            "main_pid_start_ticks": start["main_pid_start_ticks"],
            "main_start_sha256": candidate.replay.file_sha(start_path),
            "launch_sha256": candidate.replay.file_sha(launch_path),
            "lease_invocation_sha256": candidate.replay.file_sha(lease_path),
            "manifest_sha256": candidate.replay.file_sha(candidate.MANIFEST)}


def checked_chunked_scores(ns, report, rank, owner, binding, frozen):
    ticks = json.loads((ns["OUT"] / "monitor_worker_ticks.json").read_text())
    if (ticks.get("invocation_id") != owner["invocation_id"] or
            ticks.get("control_group") != owner["control_group"] or
            set(ticks.get("workers", {})) != set(candidate.replay.UUIDS) or
            len(set(row["pid"] for row in ticks["workers"].values())) != 6):
        raise RuntimeError("Actual worker start-time binding differs")
    worker = ticks["workers"][candidate.replay.UUIDS[rank]]
    if worker.get("pid") != binding["workers"][candidate.replay.UUIDS[rank]]:
        raise RuntimeError("Actual worker PID differs between bindings")
    full = report["comparison"]["learner_raw_logprobs"]
    allocated, reserved = report.get("peak_cuda_allocated_gib"), report.get("peak_cuda_reserved_gib")
    if (any(type(value) not in (int, float) or not math.isfinite(value) or value < 0
            for value in (allocated, reserved)) or allocated > reserved or
            reserved > candidate.REQUEST["per_gpu_peak_vram_gib_estimate_by_index"][rank]):
        raise RuntimeError("Rank allocator peak evidence missing or exceeds bound")
    ids = frozen["prompt"] + frozen["generated"]
    for label in candidate.LABELS:
        count = 183 if label == "full" else candidate.replay.PREFIX_ACTION_INDICES[label] + 1
        saved = json.loads((ns["OUT"] / f"chunked_rank_{rank}_{label}.json").read_text())
        scores = saved.get("scores")
        required = 60 * math.ceil((1302 + count) / 1024)
        operators = saved.get("operator_counts") or {}
        if (saved.get("schema_version") != 1 or type(saved.get("rank")) is not int or
                saved.get("rank") != rank or saved.get("label") != label or
                saved.get("gpu_uuid") != candidate.replay.UUIDS[rank] or
                saved.get("worker_pid") != worker["pid"] or saved.get("worker_start_ticks") != worker["start_ticks"] or
                type(worker.get("start_ticks")) is not int or worker["start_ticks"] <= 0 or
                saved.get("invocation_id") != owner["invocation_id"] or
                saved.get("manifest_sha256") != owner["manifest_sha256"] or
                saved.get("factory") != candidate.FACTORY["name"] or
                saved.get("selected_attention_backend") != candidate.FACTORY["attention_backend"] or
                saved.get("lora_rank") != 32 or
                (saved.get("rank"), saved.get("alpha"), saved.get("token_chunk")) != (rank, 64, 1024) or
                saved.get("module_counts") != {"q": 60, "v": 50, "q_norm": 60, "mlp": 60} or
                saved.get("installed_attention_module_globals_modified") is not False or
                saved.get("bf16_reduction_before") is not True or saved.get("bf16_reduction_after") is not True or
                saved.get("optimizer_step") is not False or saved.get("backward_measured") is not False or
                saved.get("target_context_qualified") is not False or
                saved.get("legacy_rank_report_backend_field") != "math_sdpa; not authoritative for this binding" or
                saved.get("action_positions") != list(range(1302, 1302 + count)) or
                saved.get("input_ids_sha256") != candidate.replay.digest(json.dumps(ids[:1302 + count], separators=(",", ":")).encode()) or
                type(scores) is not list or len(scores) != count or
                any(type(x) not in (int, float) or not math.isfinite(x) for x in scores) or
                saved.get("score_array_sha256") != candidate.replay.digest(json.dumps(scores, separators=(",", ":")).encode()) or
                any(type(value) is not int or value < 0 for value in operators.values()) or
                operators.get("aten::_scaled_dot_product_efficient_attention", 0) < required or
                any(value and any(fallback in name for fallback in
                                  ("_scaled_dot_product_attention_math", "_scaled_dot_product_flash_attention", "_scaled_dot_product_cudnn_attention"))
                    for name, value in operators.items())):
            raise RuntimeError("Actual chunked worker/factory/dispatch/score identity differs")
        if label == "full":
            if scores != full:
                raise RuntimeError("Actual full chunked scores differ from rank report")
        elif report["sampled_suffix_invariance"][label] != candidate.replay.compare_prefix(full, scores, count - 1):
            raise RuntimeError("Actual prefix chunked scores contradict suffix report")


def monitor_namespace():
    """Keep original module globals intact while reusing its exact control loop."""
    ns = dict(prior.__dict__)
    ns.update(OUT=OUT, UNIT=UNIT, PLAN=PLAN, candidate=candidate)
    for name, value in prior.__dict__.items():
        if isinstance(value, FunctionType) and value.__module__ == prior.__name__:
            clone = FunctionType(value.__code__, ns, value.__name__, value.__defaults__, value.__closure__)
            clone.__kwdefaults__ = value.__kwdefaults__
            ns[name] = clone
    ns["check_plan"] = check_plan
    ns["returned_owner"] = lambda manifest, plan, current=None: returned_owner(ns, manifest, plan, current)
    ns["checked_precision_scores"] = lambda *args: checked_chunked_scores(ns, *args)
    original_workers = ns["selected_workers"]

    def selected_workers(uuids, cgroup):
        workers = original_workers(uuids, cgroup)
        if len(workers) == 6:
            if len(set(workers.values())) != 6:
                raise RuntimeError("Selected GPU workers are not six distinct processes")
            owner = json.loads((OUT / "monitor_ownership.json").read_text())
            observed = {"invocation_id": owner["invocation_id"], "control_group": cgroup,
                        "workers": {uuid: {"pid": pid, "start_ticks": int(Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()[19])}
                                    for uuid, pid in workers.items()}}
            path = OUT / "monitor_worker_ticks.json"
            if path.exists():
                if json.loads(path.read_text()) != observed:
                    raise RuntimeError("Selected worker start-time turnover")
            else:
                with path.open("x") as stream:
                    json.dump(observed, stream, sort_keys=True)
                    stream.write("\n")
                    stream.flush()
                    os.fsync(stream.fileno())
        return workers

    ns["selected_workers"] = selected_workers
    return ns


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.dry_run:
        plan, _ = check_plan()
        print(json.dumps({"dry_run": True, "unit": UNIT, "manifest_sha256": plan["manifest_sha256"]}))
    else:
        monitor_namespace()["run"]()
