"""CPU report only: default dry; publish create-only after the verified cycle."""
import argparse
import csv
import datetime as dt
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / "grpo_workstation_lab"
REPORTS = LAB / "reports"
CYCLE = REPORTS / "actual_genuine_K6_engineering27_cycle_verified_v1.json"
UPDATE = LAB / "experiments/K6ENGINEERINGUPDATE26B"
RESTORE = LAB / "experiments/K6ENGINEERINGRESTOREONLY27"
DEADLINE = "2026-10-03T02:04:35.983840+00:00"
DEADLINE_OBSERVATION = {
    "observed_at_utc": "2026-10-03T02:17:46.529359+00:00",
    "path": "grpo_workstation_lab/experiments/K6ENGINEERINGUPDATE26B/unit.log",
    "prefix_bytes": 32950,
    "prefix_sha256": "f34401e540382a6eea7282bf99bc0bd0ab1a1ee1a23f7df5c0fa7fbc2eff037f",
    "completed_backward_rounds_all6": 22,
    "published_updated_directory_present": False,
    "restore_directory_present": False,
    "optimizer_export_resume_success_verified_at_observation": False,
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def reference(path, pins):
    path = path.resolve()
    require(path.is_relative_to(ROOT), "Proof must be in this workspace")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    relative = str(path.relative_to(ROOT))
    pins[relative] = digest
    return {"path": relative, "sha256": digest}


def load(path, pins):
    proof = reference(path, pins)
    return json.loads(path.read_text()), proof


def verified_cycle(pins):
    cycle, proof = load(CYCLE, pins)
    require(cycle["kind"] == "actual_genuine_K6_engineering27_cycle_verified_v1"
            and cycle["status"] == "actual_full130_K6_one_update_export_all6_zero_step_restore_verified",
            "Exact verified cycle report required")
    for key, expected in {
        "actions": 44754, "segments": 130, "world_size": 6,
        "optimizer_steps": 1, "restore_extra_optimizer_steps": 0,
        "actual_all6_zero_step_restore_verified": True,
        "actual_all6_saved_optimizer_step1_and_RNG_exact": True,
        "source_bound_frozen_base_checks_reached_in_all6_update_receipts": True,
        "saved_rank_state_hashes_verified_by_CPU_preflight": True,
        "canonical_matched_policy_qualified": False,
        "learner_serving_density_equivalence_qualified": False,
        "strict_actor_learner_parity_passed": False,
    }.items():
        require(cycle.get(key) == expected, "Cycle prerequisite differs: " + key)
    updates, restores = cycle["actual_update_ranks"], cycle["actual_restore_ranks"]
    require(sorted(row["rank"] for row in updates) == list(range(6))
            and sorted(row["rank"] for row in restores) == list(range(6)), "All six rank receipts required")
    require(sum(row["real_segments"] for row in updates) == 130
            and all(row["rounds"] == 22 and row["optimizer_steps"] == 1
                    and math.isfinite(row["grad_norm"]) and row["grad_norm"] > 0
                    and math.isfinite(row["backward_seconds"]) and row["backward_seconds"] > 0
                    for row in updates), "Complete genuine update metrics required")
    require(all(row["extra_optimizer_steps"] == 0 and row["saved_optimizer_step_values"] == [1.0]
                and row["CPU_CUDA_RNG_exact"] is True and row["exported_vs_restored_scores_exact"] is True
                for row in restores), "Exact zero-extra-step resume required")
    # Reuse the root verifier's full closure; verify only small primary receipts here.
    paths = [LAB / "orchestration/verify_actual_engineering27_cycle_v1.py"]
    paths += [UPDATE / "updated" / f"update-rank{i}.json" for i in range(6)]
    paths += [RESTORE / f"rank_{i}_result.json" for i in range(6)]
    for path in paths:
        item = reference(path, pins)
        require(cycle["source_sha256"].get(item["path"]) == item["sha256"], "Cycle primary receipt changed")
    prefix = (ROOT / DEADLINE_OBSERVATION["path"]).read_bytes()[:DEADLINE_OBSERVATION["prefix_bytes"]]
    require(hashlib.sha256(prefix).hexdigest() == DEADLINE_OBSERVATION["prefix_sha256"],
            "Saved post-deadline progress prefix changed")
    return cycle, proof


def sampled_resources(directory, owner, pins):
    observations, proofs = {}, []
    for path in sorted(directory.glob("parent_actual_cgroup_RAM_GPU*timeline*.jsonl")):
        raw = path.read_bytes()
        proofs.append({"path": str(path.relative_to(ROOT)), "consumed_prefix_bytes": len(raw),
                       "consumed_prefix_sha256": hashlib.sha256(raw).hexdigest(),
                       "whole_live_file_immutability_claimed": False})
        for line in raw.decode().splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue  # An append in progress is outside the complete sampled rows.
            if row.get("original_invocation_id") == owner["invocation_id"]:
                observations[row["utc"]] = row
    rows = [observations[key] for key in sorted(observations)]
    launch = directory / "launch.json"
    started = None
    if launch.is_file():
        record, launch_proof = load(launch, pins)
        started = record.get("utc")
    else:
        launch_proof = None
    gpu = {i: {"util": [], "used_MiB": []} for i in range(6)}
    for row in rows:
        if row.get("GPU_query_returncode") == 0:
            for values in csv.reader(row.get("selected_GPU_csv", "").splitlines()):
                if len(values) == 5 and values[0].strip().isdigit():
                    index = int(values[0])
                    if index in gpu:
                        gpu[index]["util"].append(int(values[2].strip().split()[0]))
                        gpu[index]["used_MiB"].append(int(values[3].strip().split()[0]))
    terminal = [row["utc"] for row in rows if row.get("unit_properties", {}).get("ActiveState") in ("inactive", "failed")]
    active = [row["utc"] for row in rows if row.get("unit_properties", {}).get("ActiveState") == "active"]
    wall = None
    if started and active:
        start = dt.datetime.fromisoformat(started)
        wall = {"launch_to_last_observed_active_seconds": (dt.datetime.fromisoformat(active[-1]) - start).total_seconds(),
                "launch_to_first_observed_terminal_seconds":
                (dt.datetime.fromisoformat(terminal[0]) - start).total_seconds() if terminal else None,
                "scope": "Sampled completion interval including launch/load/audit; not an exact operator stopwatch."}
    peaks = [int(row["memory.peak"]) for row in rows if str(row.get("memory.peak", "")).isdigit()]
    return {"proofs": proofs, "launch_proof": launch_proof, "launch_utc": started,
            "complete_unique_samples": len(rows), "first_sample_utc": rows[0]["utc"] if rows else None,
            "last_sample_utc": rows[-1]["utc"] if rows else None, "wall_time_observation": wall,
            "observed_cgroup_peak_GiB": max(peaks) / 1024**3 if peaks else None,
            "sampled_GPU_metrics": {str(i): {"samples": len(v["util"]),
                "mean_sample_utilization_percent": sum(v["util"]) / len(v["util"]) if v["util"] else None,
                "maximum_sample_utilization_percent": max(v["util"], default=None),
                "maximum_driver_used_MiB": max(v["used_MiB"], default=None)} for i, v in gpu.items()},
            "scope": "CPU reads of original-owner samples; irregular sample means are not time-weighted GPU duty, energy, or campaign utilization."}


def build(serving_path=None):
    pins = {}
    cycle, cycle_proof = verified_cycle(pins)
    update, update_proof = load(REPORTS / "actual_genuine_K6_engineering27_update_export_verified_v1.json", pins)
    require(update_proof["sha256"] == "15b7dd48eae18486c7dc985ba0f48b12225bd7f733c430629fa58785416d6b79"
            and update["optimizer_steps"] == 1 and update["actions"] == 44754 and update["segments"] == 130
            and update["original_owner"] == cycle["original_update_owner"]
            and update["ranks"] == cycle["actual_update_ranks"]
            and update["actual_checked_export"] == cycle["actual_checked_export"], "Immutable actual update/export proof differs")
    inventory, inventory_proof = load(REPORTS / "reproduction_evidence_inventory_CPU_v1.json", pins)
    _, skeleton_proof = load(REPORTS / "reproduction_final_decision_skeleton_CPU_v2.json", pins)
    draft_proof = reference(REPORTS / "reproduction_final_decision_ready_draft_CPU_v3.md", pins)
    capacity, capacity_proof = load(REPORTS / "actual_factory25_fullmodel32768_backward_verified_v1.json", pins)
    audit, audit_proof = load(REPORTS / "actual_genuine_K6_engineering27_initial_raw_action_audit_verified_v1.json", pins)
    failure, failure_proof = load(REPORTS / "genuine_K6_engineering26A_serialization_failure_verified_v1.json", pins)
    require(capacity["all_six_actual_forward_backward_pass"] is True and capacity["combined_tokens"] == 32768,
            "Actual full-model32768 capacity proof required")
    require(audit["actions"] == 44754 and audit["segments"] == 130
            and audit["strict_actor_learner_parity_passed"] is False, "Original full action audit required")
    extension = cycle["supplemental_operations_runtime_only_amendment"]
    require(extension and extension["original_timeout_seconds"] == 5500 and extension["effective_timeout_seconds"] == 7800
            and extension["source_and_training_scope_unchanged"] is True
            and extension["user_deadline_extension_approval_received"] is False, "Honest runtime-only amendment proof required")
    for item in extension["proofs"]:
        observed = reference(Path(item["path"]), pins)
        require(observed["sha256"] == item["sha256"], "Runtime amendment proof changed")
    serving = {"status": "pending_no_verified_neutral_serving_artifact", "quality_pilots": "deferred",
               "quality_or_density_equivalence_qualified": False}
    if serving_path:
        require(serving_path.resolve().parent == REPORTS, "Optional serving report must be under reports")
        row, proof = load(serving_path, pins)
        require(row.get("actual_updated_adapter_neutral_serving_verified") is True
                and row.get("canonical_matched_policy_qualified") is False
                and row.get("exported_adapter_sha256") == cycle["actual_checked_export"]["adapter_tensor_sha256"],
                "Optional serving report must explicitly verify the same export; never infer quality")
        serving.update(status="actual_neutral_serving_verified_only", proof=proof, kind=row.get("kind"))
    smoke = {k: v for k, v in inventory["controlled_inference_smoke"].items() if k != "episodes"}
    broader = {k: v for k, v in inventory["broader_inference_partial"].items() if k not in ("episodes", "short_context_recorded_reservations")}
    reference(Path(__file__), pins)
    return {"kind": "reproduction_engineering27_measured_final_decision_v1", "schema_version": 1,
            "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "status": "one_genuine_K6_engineering_update_export_resume_verified_reproduction_unestablished",
            "engineering_milestone_verified": True, "original_full_goal_complete": False,
            "canonical_matched_policy_qualified": False, "literal_paper_reproduction_verified": False,
            "cycle": {k: v for k, v in cycle.items() if k != "source_sha256"}, "cycle_proof": cycle_proof,
            "actual_update_export_proof": update_proof,
            "fullmodel32k": {"proof": capacity_proof, "metrics": {k: v for k, v in capacity.items() if k != "source_and_raw_proofs"}},
            "initial_genuine_action_audit": {"proof": audit_proof, "metrics": {k: v for k, v in audit.items() if k != "source_and_raw_proofs"}},
            "deadline": {"original_10hour_target_met": False, "original_deadline_utc": DEADLINE,
                         "post_deadline_pre_cycle_observation": DEADLINE_OBSERVATION,
                         "runtime_only_amendment": extension, "scope": "Runtime was extended without changing the original deadline or claiming that it was met."},
            "training_scope": {"proof": inventory_proof, "rollouts": 6, "segments": 130, "actions": 44754,
                               "accepted_compactions": 0, "resum_segment_indices": [0],
                               "restore_evaluation_scope": cycle["evaluation_scope"],
                               "VJP_scope": "NativeMarlin frozen forward uses denseeffectiveBF16 input VJP; installedC RMS forward uses audited local Torch surrogate VJP. Exact finiteprecision backend derivatives are unproved."},
            "preserved26A_failure": {"proof": failure_proof, "metrics": {k: v for k, v in failure.items() if k != "source_and_raw_proofs"}},
            "measured_update_resources": sampled_resources(UPDATE, cycle["original_update_owner"], pins),
            "measured_restore_resources": sampled_resources(RESTORE, cycle["original_restore_owner"], pins),
            "original_inference": {"inventory_proof": inventory_proof, "controlled_smoke": smoke, "broader_incomplete": broader,
                                   "summary_fidelity": inventory["summary_fidelity"],
                                   "actual32k_serving": inventory["actual_combined32k_serving"],
                                   "historical_utilization_scope": inventory["measured_parallelism_and_utilization"]},
            "paper_and_transfer_scope": inventory["paper_and_transfer_scope"],
            "model_and_protocol_variance": {"proof": inventory_proof,
                "prior_measured_backend_controls": inventory["canonical_actor_learner_parity"],
                "scope": "Actor/learner backends and finiteprecision surrogates differ; historical hardware assignments and protocol budgets confound inference comparisons. These observations do not prove fundamental hardware infeasibility or identical behavior-policy arithmetic."},
            "optional_postupdate_serving": serving,
            "paired_pilot_scope": {"status": "deferred_no_quality_result_claimed", "tasks": ["#1 rich_3471", "#78 fastapi_14616"],
                                   "limits": "Two hardware-parallel pairs, each with sequential base/updated episodes; actual frozen parent allows1500s per episode/3600s per pair, plus actor startup/sync. No matching task/hardware duration supports a quick finish.",
                                   "protocol_proof": reference(LAB / "orchestration/launch_postupdate27_parallel_parent_v1.py", pins)},
            "practical_conclusion": "Verified32k execution and one genuine full-K6 engineering cycle establish an execution milestone. Strict behavior-policy parity, robust summary fidelity, post-compaction K6 learning, statistical quality gains and literal paper reproduction remain unverified. Continue only with focused evidence for those gaps; do not treat this cycle as a reproduction or learning-gain pass.",
            "prior_readiness": {"inventory": inventory_proof, "skeleton": skeleton_proof, "draft": draft_proof},
            "source_sha256": pins}


def markdown(row):
    cycle, audit = row["cycle"], row["initial_genuine_action_audit"]["metrics"]
    capacity = row["fullmodel32k"]["metrics"]
    links = lambda item: f'[{Path(item["path"]).name}]({ROOT / item["path"]})'
    return f'''# Measured reproduction decision

**One genuine K6 engineering update, export and fresh resume is verified. The full reproduction goal is not established, and the original ten-hour deadline was missed.**

## Verified engineering milestone

- Full-model 32768 combined tokens (16384 prompt + 16384 actions) completed forward/backward on all six GPUs, with finite adapter gradients, no frozen-base gradients and unchanged sentinels. Maximum cycle: {capacity['maximum_forward_backward_cycle_seconds']:.1f}s; measured host peak: {capacity['actual_cgroup_host_peak_GiB']:.2f}GiB. {links(row['fullmodel32k']['proof'])}
- Six genuine rollouts, 130 segments and 44754 action tokens completed one optimizer update across 22 rounds. Maximum measured full backward duration: {max(r['backward_seconds'] for r in cycle['actual_update_ranks']):.1f}s. Export was checked, and all six fresh restore workers verified saved optimizer step 1, exact CPU/CUDA RNG and exported-versus-restored first-segment scores, with zero additional optimizer steps. Maximum measured fresh restore duration: {max(r['elapsed_seconds'] for r in cycle['actual_restore_ranks']):.1f}s. The score comparison covers original trajectory 0/segment 0; it is not an audit of all 130 updated-policy segments. {links(row['actual_update_export_proof'])}, {links(row['cycle_proof'])}
- Strict actor/learner parity remains **failed**: mean absolute drift {audit['mean_abs_error']:.8f}, maximum {audit['max_abs_error']:.8f}, against fixed 0.02/0.10 limits. Raw behavior probabilities/rewards were retained; {audit['PPO_clipped_actions']} actions clipped and {audit['log_ratio_clamp_saturated_actions']} saturated the log-ratio clamp. This is an engineering cycle, not a matched-policy qualification. {links(row['initial_genuine_action_audit']['proof'])}

## Deadline, compute and limitations

At 02:17:46 UTC, all 22 backward rounds had completed but the published update and restore directory were still absent, after the original 02:04:35.98 UTC deadline. The root runtime-only amendment preserved the full 130-segment objective and source, extended 5500s to 7800s, and did not rewrite the deadline or record user extension approval. The earlier 26A serializer failure remains failed evidence. {links(row['preserved26A_failure']['proof'])}

The JSON records saved update/restore launch and sampled terminal intervals, cgroup RAM peaks and all-six-GPU sampled utilization when present. These are measured samples, not whole-campaign GPU duty or monetary cost. Native forward operations use the audited dense/local Torch VJP surrogates; exact finiteprecision backend derivatives are unproved.

The current K6 group had **zero compactions**, all 130 ReSum indices 0. Thus this cycle does not validate post-compaction learning. Neutral serving status: {row['optional_postupdate_serving']['status']}; paired quality pilots remain deferred, with no quality result inferred.

## Existing inference evidence

The complete 24-episode smoke resolved 7/8 append, 4/8 recent and 5/8 summary episodes. Only five summary tasks actually compacted. Hardware assignment, trajectories and concurrent load confound comparisons. The broader 288-episode plan has 60 completed original episodes and zero complete three-arm task/seed triplets; partial arm rates are not paired efficacy estimates. Summary-fidelity failures remain unresolved. Token totals, episode-duration sums and scoped utilization observations are retained in the linked inventory and final JSON. {links(row['prior_readiness']['inventory'])}

## Decision

Treat the completed cycle as a useful engineering milestone. Strict policy parity, faithful summaries, post-compaction K6 learning and statistical quality gains still need evidence. Literal paper reproduction is not established: this Gemma/SWE K6/rank 32/LR 1e-5 transfer differs from the paper's group 8/batch 64/LR 2e-6/four-epoch and whole-rollout budget. [Primary paper, Appendix D.2]({row['paper_and_transfer_scope']['primary_reference']}).

Retain the verified artifacts and failed gates. Further work should target these remaining gaps; do not report a reproduction or learning-gain pass from this engineering cycle.
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", help="Create both final reports only after the verified cycle exists")
    parser.add_argument("--serving-report", type=Path, help="Optional explicitly verified neutral-serving report for the same export")
    args = parser.parse_args()
    if not args.execute or not CYCLE.is_file():
        print(json.dumps({"status": "pending", "actual_final_report_created": False,
                          "verified_cycle_report_present": CYCLE.is_file(),
                          "reason": "Default dry writes nothing" if not args.execute else "Verified update/export/all6 fresh restore receipt absent"}))
        return
    try:
        row = build(args.serving_report)
    except (KeyError, ValueError, OSError) as error:
        print(json.dumps({"status": "pending", "actual_final_report_created": False, "prerequisite_error": str(error)}))
        return
    output = REPORTS / "reproduction_engineering27_measured_final_decision_v1.json"
    document = output.with_suffix(".md")
    require(not output.exists() and not document.exists(), "Create-only final reports already exist")
    text = markdown(row)
    with output.open("x") as stream:
        json.dump(row, stream, indent=2, sort_keys=True)
        stream.write("\n")
    with document.open("x") as stream:
        stream.write(text)
    print(json.dumps({"status": row["status"], "actual_final_report_created": True,
                      "engineering_milestone_verified": True, "original_full_goal_complete": False,
                      "canonical_matched_policy_qualified": False, "original_10hour_target_met": False,
                      "source_count": len(row["source_sha256"]),
                      "report_path": str(output), "report_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
                      "markdown_path": str(document), "markdown_sha256": hashlib.sha256(document.read_bytes()).hexdigest()}))


if __name__ == "__main__":
    main()
