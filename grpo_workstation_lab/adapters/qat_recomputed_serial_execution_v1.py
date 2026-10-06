"""Exact contracts for the separate BF16 learner execution package.

The draft contains missing inputs explicitly. It grants no GPU admission.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / "grpo_workstation_lab"
BASE = ROOT / "models/gemma-4-31b-it-qat-w4a16-ct"
SOURCE_RECORD = LAB / "reports/qat_recomputed_serial_update_v1_cpu_candidate.json"
EXECUTOR = LAB / "orchestration/recomputed_serial_execution_v1.py"
WORKER = LAB / "adapters/qat_recomputed_serial_worker_v1.py"
PYTHON = ROOT / "benchmarks/.venv/bin/python"
UUIDS = [g["uuid"] for g in json.loads((LAB / "inventory/hardware.json").read_text())["gpus"][:6]]
BASE_SHA = json.loads((LAB / "experiments/NATURAL17RECOMPUTEDREPLAY1/manifest.json").read_text())["base_sha256"]
CONTRACT = {"kind": "qat_recomputed_serial_update_v1", "base_model": BASE.name,
            "adapter_dtype": "bfloat16", "rank": 32, "alpha": 64, "group_size": 6,
            "world_size": 6, "activation_storage": "cpu", "schedule": "one_real_per_round",
            "clip_epsilon": 0.2, "kl_coefficient": 0.0, "grad_clip_norm": 1.0}
CONTROLS = {"sample_interval_seconds": 5, "ready_timeout_seconds": 60,
            "idle_no_progress_seconds": 600, "automatic_retry": False, "parent_only_launch": True,
            "main_cpu_quota_percent": 1600, "main_memory_max_bytes": 160 * 1024**3}
EXTRA_SOURCES = {
    "grpo_workstation_lab/adapters/qat_recomputed_serial_execution_v1.py",
    "grpo_workstation_lab/adapters/qat_recomputed_serial_worker_v1.py",
    "grpo_workstation_lab/orchestration/recomputed_serial_execution_v1.py",
    "grpo_workstation_lab/tests/test_recomputed_serial_execution_v1.py",
    "grpo_workstation_lab/adapters/prepare_qat_rollouts.py",
    "grpo_workstation_lab/adapters/group_rollout.py",
    "benchmarks/resum_context.py", "benchmarks/task_ids.json",
    "grpo_workstation_lab/inventory/hardware.json",
    "grpo_workstation_lab/reports/qat_recomputed_serial_update_v1_cpu_candidate.json",
    "grpo_workstation_lab/experiments/NATURAL17RECOMPUTEDREPLAY1/manifest.json",
    "grpo_workstation_lab/orchestration/reconcile.py",
}


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def control_sha(manifest):
    bound = {k: v for k, v in manifest.items() if k not in
             {"control_sha256", "independent_review", "prerequisites", "status"}}
    return hashlib.sha256(json.dumps(bound, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def resources(out):
    return {"artifact_root": str(out), "physical_gpu_indices": list(range(6)), "gpu_uuids": UUIDS,
            "per_gpu_peak_vram_gib_estimate_by_index": [23, 23, 21, 21, 21, 23],
            "per_gpu_allocator_cap_gib_by_index": [22, 22, 20, 20, 20, 22],
            "per_gpu_reserve_gib": 2, "cpu_threads": 17,
            "host_ram_peak_gib_estimate": 121, "host_ram_reserve_gib": 40,
            "docker_slots": 0, "ports": [29676], "disk_free_min_gib": 100,
            "disk_output_quota_gib": 4, "timeout_seconds": 7200, "timeout_stop_seconds": 90}


def commands(path, manifest):
    env = ["/usr/bin/env", "QAT_LAB_GPU_LEASE=1", "CUDA_DEVICE_ORDER=PCI_BUS_ID",
           "CUDA_VISIBLE_DEVICES=0,1,2,3,4,5", "OMP_NUM_THREADS=2", "MKL_NUM_THREADS=2",
           "PYTHONDONTWRITEBYTECODE=1"]
    return (env + [str(PYTHON), str(EXECUTOR), "--manifest", str(path), "--executor"],
            [str(ROOT / "benchmarks/.venv/bin/torchrun"), "--nnodes=1", "--nproc-per-node=6",
             "--max-restarts=0", "--master-addr=127.0.0.1", "--master-port=29676",
             str(WORKER), "--manifest", str(path)])


def args_for(manifest):
    runtime, inputs = manifest["runtime_contract"], manifest["inputs"]
    return argparse.Namespace(base=BASE, rollouts=Path(inputs["rollouts"]),
        provenance=Path(inputs["provenance"]), output=Path(manifest["resource_request"]["artifact_root"]) / "checkpoint",
        resume=Path(inputs["resume"]) if inputs["resume"] else None,
        policy_version=runtime["policy_version"], next_policy_version=runtime["next_policy_version"],
        base_sha256=runtime["base_sha256"], learning_rate=runtime["learning_rate"],
        maximum_segment_tokens=runtime["maximum_segment_tokens"], backward_only=runtime["backward_only"], preflight=False)


def draft(run_id="RECOMPUTEDSERIALGPU1"):
    out = LAB / "experiments" / run_id
    manifest = {"schema_version": 1, "kind": "qat_recomputed_serial_execution_v1", "id": run_id,
        "status": "draft_missing_real_inputs_and_review", "inputs_bound": False,
        "inputs": {"rollouts": str(LAB / "experiments/RECOMPUTEDSERIALK6PREPARATION1/prepared_rollouts.json"),
                   "provenance": str(LAB / "experiments/RECOMPUTEDSERIALK6PREPARATION1/prepared_rollouts_provenance.json"),
                   "resume": None},
        "runtime_contract": {**CONTRACT, "base_sha256": BASE_SHA, "policy_version": "base",
            "next_policy_version": "bf16_serial_u1", "learning_rate": 1e-5,
            "maximum_segment_tokens": 32768, "backward_only": True,
            "prepared_sha256": None, "provenance_sha256": None, "resume_state_sha256": None},
        "resource_request": resources(out), "controls": dict(CONTROLS),
        "learner_source_sha256": load(SOURCE_RECORD)["source_sha256"],
        "package_source_sha256": {}, "independent_review": None, "prerequisites": None}
    manifest["command"], manifest["learner_command"] = commands(out / "manifest.json", manifest)
    names = set(manifest["learner_source_sha256"]) | EXTRA_SOURCES
    manifest["package_source_sha256"] = {name: sha(ROOT / name) for name in sorted(names)}
    manifest["control_sha256"] = control_sha(manifest)
    return manifest


def validate(path, execution=False):
    path, manifest = Path(path).resolve(), load(path)
    run_id = manifest.get("id", "")
    require(re.fullmatch(r"RECOMPUTEDSERIAL[A-Z0-9]+", run_id), "Execution run ID differs")
    out = LAB / "experiments" / run_id
    require(path == out / "manifest.json", "Execution manifest root differs")
    source = load(SOURCE_RECORD)["source_sha256"]
    package = manifest.get("package_source_sha256", {})
    runtime = manifest.get("runtime_contract", {})
    require(manifest.get("schema_version") == 1 and manifest.get("kind") == "qat_recomputed_serial_execution_v1"
        and manifest.get("learner_source_sha256") == source and set(package) == set(source) | EXTRA_SOURCES
        and manifest.get("resource_request") == resources(out)
        and manifest.get("controls") == CONTROLS
        and manifest.get("control_sha256") == control_sha(manifest), "Source/resource/control contract differs")
    for name, expected in package.items():
        require(sha(ROOT / name) == expected, f"Package source changed: {name}")
    require(manifest.get("command") == commands(path, manifest)[0]
        and manifest.get("learner_command") == commands(path, manifest)[1], "Execution commands differ")
    require(set(runtime) == set(CONTRACT) | {"base_sha256", "policy_version", "next_policy_version",
        "learning_rate", "maximum_segment_tokens", "backward_only", "prepared_sha256", "provenance_sha256", "resume_state_sha256"}
        and all(runtime.get(k) == v for k, v in CONTRACT.items()) and runtime["base_sha256"] == BASE_SHA
        and runtime["maximum_segment_tokens"] in (32768, 65536) and type(runtime["backward_only"]) is bool
        and type(runtime["learning_rate"]) in (int, float) and math.isfinite(runtime["learning_rate"])
        and runtime["learning_rate"] > 0 and runtime["policy_version"] != runtime["next_policy_version"],
        "BF16 learner runtime contract differs")
    require(set(manifest.get("inputs", {})) == {"rollouts", "provenance", "resume"}, "Input fields differ")
    if execution:
        require(manifest.get("inputs_bound") is True and manifest.get("status") == "approved_for_one_bounded_execution",
                "Missing real inputs or independent admission")
        import qat_recomputed_serial_update_v1 as learner
        args = args_for(manifest)
        require(learner.CONTRACT == CONTRACT and learner.runtime_contract(args) == runtime, "Bound runtime input hashes differ")
        proof = learner.verify_preparation(args.rollouts, args.provenance, BASE_SHA)
        records = load(args.rollouts)
        learner.validate_rollouts(args.rollouts, args.policy_version, BASE_SHA, args.maximum_segment_tokens)
        verify_episode_sources(proof, records, args)
        if args.resume:
            learner.verify_resume(args.resume, args.policy_version, records[0]["policy_checkpoint"], BASE_SHA, runtime["prepared_sha256"])
        else:
            require(args.policy_version == "base", "A non-base policy requires checkpoint resume")
        verify_prerequisites(manifest)
    return manifest


def checked_link(link):
    require(isinstance(link, dict) and set(link) == {"path", "sha256"}
        and sha(link["path"]) == link["sha256"], "Raw evidence link absent or changed")
    return load(link["path"])


def verify_episode_sources(proof, records, args):
    """Compare prepared tokens/rewards to six immutable verifier/capture sources."""
    import prepare_qat_rollouts as prepare
    episodes = proof.get("verified_episode_sources")
    require(isinstance(episodes, list) and len(episodes) == 6, "Six raw verified episodes are required")
    graders, snapshots = set(), set()
    task_id = records[0]["task_id"]
    task = prepare.task_metadata(task_id)
    archive = ROOT / "data/snapshots" / f"{task_id}.tgz"
    expected_snapshot = (sha(archive), prepare.snapshot_head(archive))
    for record, episode in zip(records, episodes):
        directory = Path(episode["run_dir"])
        names = ["result.json", "training_calls.jsonl", "context_requests.jsonl", "trajectory.json",
                 "verification_pytest.log", "verification_setup.log", "agent.patch", "server_config.json"]
        if (directory / "context_events.jsonl").exists():
            names.append("context_events.jsonl")
        for name in names:
            p = directory / name
            require(proof["source_hashes"].get(str(p.resolve())) == sha(p), "Raw episode source differs")
        result = load(directory / "result.json")
        verdict = result.get("verification", {})
        require(result.get("status") == "complete" and result.get("instance_id") == record["task_id"]
            and result.get("capture_training_data") is True and result.get("base_commit") == task["base_commit"]
            and result.get("server_config_sha256") == sha(directory / "server_config.json")
            and type(verdict.get("resolved")) is bool
            and verdict.get("pytest_exit_code") == (0 if verdict["resolved"] else 1)
            and (verdict["resolved"] or verdict.get("failure_stage") == "pytest")
            and all(result.get(k) == record[k] for k in
                ("rollout_id", "policy_version", "policy_base", "policy_checkpoint"))
            and float(verdict["resolved"]) == record["reward"], "Verifier/policy/reward identity differs")
        grader = (result.get("grader_version"), result.get("grader_image_id"))
        require(all(grader) and record["reward_source"] == "grader:" + ":".join(grader), "Real grader identity differs")
        graders.add(grader)
        snapshots.add((result.get("snapshot_sha256"), result.get("snapshot_head")))
        calls = prepare.jsonl(directory / "training_calls.jsonl")
        requests = prepare.jsonl(directory / "context_requests.jsonl")
        events = prepare.jsonl(directory / "context_events.jsonl") if "context_events.jsonl" in names else []
        require(calls and len(calls) == result.get("model_calls"), "Complete behavior capture count differs")
        agent_requests = [x for x in requests if x.get("request_kind") == "agent"]
        require(len(agent_requests) == len(calls), "Agent request capture count differs")
        for index, (call, request) in enumerate(zip(calls, agent_requests)):
            require(all(row.get(k) == record[v] for row in (call, request) for k, v in
                {"task_id": "task_id", "rollout_id": "rollout_id", "policy_version": "policy_version",
                 "policy_base": "policy_base", "checkpoint_id": "policy_checkpoint"}.items()), "Raw behavior policy differs")
            require(call.get("segment_index") == request.get("segment_index") == index
                and call.get("training_eligible") is True and call.get("policy_precision") == "quantized"
                and call.get("sampling", {}).get("top_k") == 0
                and request.get("temperature") == request.get("top_p") == 1,
                "Behavior segment eligibility/sampling differs")
            prompt, completion, probabilities = (call[k] for k in
                ("prompt_token_ids", "completion_token_ids", "selected_logprobs"))
            logs = ((call.get("response", {}).get("choices") or [{}])[0].get("logprobs") or {}).get("content")
            require(call.get("response", {}).get("prompt_token_ids") == prompt and isinstance(logs, list)
                and len(logs) == len(completion) == len(probabilities) and all(
                    entry.get("token") == f"token_id:{token}" and entry.get("logprob") == probability
                    for entry, token, probability in zip(logs, completion, probabilities)),
                "Raw selected-token response differs")
        segments = prepare.segments_from_capture(requests, calls, events, record["policy_checkpoint"],
            summary_checkpoint=proof["summary_checkpoint"], input_cap=32768, output_cap=32768,
            context=args.maximum_segment_tokens, trajectory_messages=load(directory / "trajectory.json")["messages"])
        counts = [{"input_tokens": len(c["prompt_token_ids"]), "output_tokens": len(c["completion_token_ids"])} for c in calls]
        require(segments == record["segments"] and counts == record["request_token_counts"], "Prepared tokens/probabilities/budgets differ from raw capture")
    require(len({e["run_dir"] for e in episodes}) == 6 and len(graders) == 1
        and snapshots == {expected_snapshot}, "Equivalent snapshots or verifier group differ")


def reviewed_inputs(manifest):
    """Small source/review links for the monitor; no rollout or tensor loading."""
    runtime = manifest["runtime_contract"]
    required = {"tiled_cuda", "natural_policy_parity", "resources"}
    if not runtime["backward_only"]:
        required.add("backward32k")
    links = manifest.get("prerequisites", {})
    require(isinstance(links, dict) and set(links) == required, "Required raw prerequisites differ")
    reports = {k: checked_link(v) for k, v in links.items()}
    review = checked_link(manifest.get("independent_review"))
    require(review.get("kind") == "qat_recomputed_serial_update_v1_review" and review.get("status") == "pass"
        and review.get("source_sha256") == manifest["learner_source_sha256"]
        and review.get("package_source_sha256") == manifest["package_source_sha256"]
        and review.get("candidate_control_sha256") == manifest["control_sha256"]
        and review.get("runtime_contract") == runtime
        and review.get("prerequisite_sha256") == {k: v["sha256"] for k, v in links.items()}, "Independent exact-control review differs")
    return reports, review


def verify_prerequisites(manifest):
    runtime, links = manifest["runtime_contract"], manifest["prerequisites"]
    reports, review = reviewed_inputs(manifest)
    import gemma_tiled_kernel_probe_v1 as kernel
    kernel.validate(load(kernel.MANIFEST), execute=True)
    tiled = reports["tiled_cuda"]
    require(Path(links["tiled_cuda"]["path"]).resolve() == kernel.OUT / "result.json"
        and tiled.get("status") == "passed_tiled_primitive_screen" and tiled.get("manifest_sha256") == sha(kernel.MANIFEST)
        and tiled.get("model_loaded") is False and tiled.get("optimizer_step") is False
        and len(tiled.get("cases", [])) == 4, "Actual tiled CUDA prerequisite differs")
    terminal_review = review.get("tiled_terminal_review")
    require(isinstance(terminal_review, dict) and set(terminal_review) == {"path", "sha256"}
        and sha(terminal_review["path"]) == terminal_review["sha256"], "Independent tiled terminal review absent or changed")
    text = Path(terminal_review["path"]).read_text()
    require("APPROVED_GEMMATILEDKERNEL1_TERMINAL" in text and sha(kernel.MANIFEST) in text
        and links["tiled_cuda"]["sha256"] in text, "Tiled terminal review does not bind the raw result")
    for index, (saved, (uuid, case)) in enumerate(zip(tiled["cases"], [(u, c) for u in kernel.GPU_UUIDS for c in kernel.CASES])):
        require(saved.get("gpu_uuid") == uuid and saved.get("case") == case and saved.get("numerical_pass") is True
            and kernel.passes_gate(saved["differences"])
            and sha(kernel.OUT / f"gpu_{index // 2}_{case[0]}.pt") == saved.get("tensor_sha256"), "Raw CUDA case differs")
        kernel.require_tiled_trace(saved["operator_counts"], (case[1] + 1023) // 1024)
    parity = reports["natural_policy_parity"]
    require(parity.get("kind") == "qat_bf16_recomputed_policy_parity_v1" and parity.get("status") == "pass"
        and parity.get("source_sha256") == manifest["learner_source_sha256"]
        and parity.get("base_sha256") == BASE_SHA and parity.get("adapter_dtype") == "bfloat16"
        and parity.get("scope") == "initial_base_zero_adapters" and parity.get("model_values_loaded") is True
        and len(parity.get("ranks", [])) == 6, "Correct BF16 natural-policy prerequisite differs")
    import natural17_learner_replay_v6 as natural
    reference = load(LAB / "experiments/NATURAL17RECOMPUTEDREPLAY1/manifest.json")
    case = natural.validate_capture(natural.CAPTURE, reference)
    require(parity.get("natural17_sha256") == reference["natural17_sha256"], "Original natural action capture changed")
    for rank, link in enumerate(parity["ranks"]):
        raw = checked_link(link)
        require(raw.get("rank") == rank and raw.get("gpu_uuid") == UUIDS[rank]
            and raw.get("source_sha256") == manifest["learner_source_sha256"], "Natural parity worker/source differs")
        for label, count in {"full": 183, "first": 1, "sliding_active": 2, "midpoint": 92}.items():
            scores = raw["raw_scores_by_label"][label]
            expected, actual = scores["actor"], scores["learner"]
            ids = case["prompt"] + case["generated"][:count]
            require(expected == case["server_scores"][:count] and scores.get("input_ids") == ids
                and scores.get("action_positions") == case["action_positions"][:count]
                and len(actual) == len(expected) == count
                and all(type(x) in (int, float) and math.isfinite(x) for x in actual + expected), "Natural raw scores/input missing or changed")
            from qat_chunked_replay_binding_v1 import require_trace
            require_trace(scores["operator_counts"], len(ids))
            errors = [abs(a - b) for a, b in zip(actual, expected)]
            require(sum(errors) / count <= .02 and max(errors) <= .10, "Unchanged natural raw-score gate failed")
    resource = reports["resources"]
    require(resource.get("kind") == "qat_recomputed_serial_resources_v1"
        and resource.get("status") == "reviewed_resource_plan"
        and resource.get("resource_request") == manifest["resource_request"], "Reviewed resource plan differs")
    if not runtime["backward_only"]:
        backward = reports["backward32k"]
        require(backward.get("kind") == "qat_recomputed_serial_terminal_v1"
            and backward.get("status") == "backward_complete" and backward.get("target_length_qualified") is True
            and backward.get("learner_source_sha256") == manifest["learner_source_sha256"]
            and backward.get("runtime_contract", {}).get("maximum_segment_tokens") == 32768
            and backward.get("runtime_contract", {}).get("backward_only") is True, "Actual reviewed 32k backward prerequisite differs")
        require(len(backward.get("rank_reports", [])) == 6, "All-six-rank backward evidence is required")
        for link in backward["rank_reports"]:
            raw = checked_link(link)
            require(raw["maximum_real_segment_tokens"] >= 32768 and raw["optimizer_steps"] == 0
                and math.isfinite(raw["grad_norm"]) and raw["grad_norm"] > 0, "Raw 32k backward evidence differs")
