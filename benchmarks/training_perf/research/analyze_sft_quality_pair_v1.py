"""Stdlib-only matched SFT quality/power readout; append-only, no promotion."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random

def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for piece in iter(lambda: stream.read(2**20), b""):
            digest.update(piece)
    return digest.hexdigest()


def read(path):
    return json.loads(path.read_text())


def percentile(values, quantile):
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lo, hi = math.floor(position), math.ceil(position)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (position - lo)


def bootstrap(native, candidate, *, samples=10000, seed=7):
    if not 1 <= samples <= 10000 or native.keys() != candidate.keys():
        raise ValueError("Bounded paired repository scores required")
    clusters = []
    for repo in sorted(native):
        a, b = native[repo], candidate[repo]
        if a["target_tokens"] != b["target_tokens"] or a["target_tokens"] <= 0:
            raise ValueError("Paired repository token denominators differ")
        clusters.append((b["nll_sum"] - a["nll_sum"], a["target_tokens"]))
    rng, draws = random.Random(seed), []
    for _ in range(samples):
        selected = [clusters[rng.randrange(len(clusters))] for _ in clusters]
        draws.append(math.fsum(x[0] for x in selected) / sum(x[1] for x in selected))
    return {"unit": "paired heldout repository clusters", "clusters": len(clusters),
        "draws": samples, "seed": seed, "method": "Percentile paired cluster bootstrap, one-sided95% upper bound",
        "upper95_nats_per_token": percentile(draws, .95),
        "median_nats_per_token": percentile(draws, .5),
        "scope": "Holdout sampling uncertainty only; no training-seed replication or guaranteed finite-sample coverage"}


def observed_target(initial, native_final, candidate_final, margin, native_loop, candidate_loop, *, candidate_initial=None):
    gain, target = initial - native_final, native_final + margin
    if gain <= margin:
        return {"status": "CENSORED_BASELINE_GAIN_NOT_BEYOND_MARGIN", "native_gain": gain,
                "target_nll": target, "qualified_time_or_energy_ratio": None}
    if candidate_initial is not None and candidate_initial <= target:
        return {"status": "CENSORED_CANDIDATE_INITIAL_ALREADY_MEETS_TARGET", "native_gain": gain,
                "target_nll": target, "qualified_time_or_energy_ratio": None}
    def crossing(final, loop):
        if final > target:
            return {"status": "RIGHT_CENSORED_TARGET_NOT_REACHED_AT6", "observed_checkpoint": None,
                    "last_observed_update": 6, "last_training_seconds": loop["seconds"]}
        return {"status": "FIRST_OBSERVED_AT6_ACTUAL_CROSSING_INTERVAL_ONLY", "observed_checkpoint": 6,
                "training_seconds_at_observation": loop["seconds"], "training_joules_at_observation": loop["joules"],
                "crossing_seconds_interval": [0., loop["seconds"]],
                "crossing_joules_interval": [0., loop["joules"]] if loop["joules"] is not None else None}
    return {"status": "MEANINGFUL_PREDECLARED_REFERENCE_TARGET", "native_gain": gain, "target_nll": target,
            "native": crossing(native_final, native_loop), "candidate": crossing(candidate_final, candidate_loop),
            "scope": "Only initial/update6 observed; no exact crossing interpolation, extrapolation or convergence claim"}


def load_job(path):
    job, receipt, launch = [read(path / name) for name in ("job.json", "receipt.json", "launch.json")]
    if sha(path / "job.json") != launch["job_sha256"]:
        raise ValueError("Job changed after dispatch")
    for name, digest in job["source_sha256"].items():
        if sha(path / "sources" / digest) != digest:
            raise ValueError(f"Frozen source evidence changed: {name}")
    result = read(path / "worker/result.json") if (path / "worker/result.json").exists() else None
    quality = read(path / "worker/quality.json") if (path / "worker/quality.json").exists() else None
    return {"path": path, "job": job, "receipt": receipt, "launch": launch, "result": result, "quality": quality}


def completed(item):
    receipt = item["receipt"]
    return (receipt.get("exit_code") == 0 and receipt.get("reason") == "completed"
            and not receipt.get("timed_out") and not receipt.get("resource_violation")
            and item["result"] is not None and item["quality"] is not None
            and set(item["quality"]) == {"initial", "update6"})


def stage_energy(result, quality):
    ranks = result["per_rank"]
    def sum_valid(values):
        return math.fsum(values) if all(x is not None for x in values) else None
    setup = sum_valid([r["setup_energy"]["joules"] for r in ranks])
    warmup = sum_valid([r["rows"][0]["energy"]["joules"] for r in ranks])
    evaluations = {name: {"seconds": max(r["energy"]["seconds"] for r in q["per_rank"]),
        "joules": sum_valid([r["energy"]["joules"] for r in q["per_rank"]])}
        for name, q in quality.items()}
    total = sum_valid([setup, warmup, result["measured_loop"]["joules"],
                      *[v["joules"] for v in evaluations.values()]])
    return {"setup_joules": setup, "warmup_joules": warmup, "evaluation": evaluations,
        "training_loop_joules": result["measured_loop"]["joules"],
        "sum_observed_stage_joules": total, "complete_pipeline_joules": None,
        "scope": "Selected GPU boards only. Evaluation includes scorer/stateguard/wait, excludes all_gather/JSON/export. Training excludes eval; observed-stage sum retains setup/warmup but omits unobserved gaps/export/bookkeeping."}


def verify_quality(quality):
    for item in quality.values():
        score = item["score"]
        if (score["real_examples"], score["physical_forward_calls"], score["padding_forward_calls"],
            score["input_tokens"], score["target_tokens"], len(score["per_repo"]), len(score["per_task"])) != (44,48,4,74311,2850,23,44):
            raise ValueError("Incomplete sealed44 heldout coverage")
        if not math.isfinite(score["nll"]) or abs(score["nll_sum"] / 2850 - score["nll"]) > 1e-12:
            raise ValueError("Invalid NLL arithmetic")
        for key in ("per_repo", "per_task", "per_family"):
            groups = score[key]
            if sum(x["target_tokens"] for x in groups.values()) != 2850 or abs(math.fsum(x["nll_sum"] for x in groups.values()) - score["nll_sum"]) > 1e-9:
                raise ValueError("Heldout grouped sums/counts differ")


def analyze(native_path, candidate_path, *, samples=10000):
    a, b = load_job(native_path), load_job(candidate_path)
    report = {"kind": "sft_quality_pair_analysis_v1", "created_utc": datetime.now(timezone.utc).isoformat(),
        "analysis_source_sha256": sha(Path(__file__)), "native": str(native_path), "candidate": str(candidate_path),
        "receipts": [x["receipt"] for x in (a, b)], "automatic_promotion": False,
        "prior_component_evidence": {"path": str(Path(__file__).with_name("fp64-contraction-sampled-interpretation-v1.json")),
            "scope": "Represented-input sampled component arithmetic evidence; separate from heldout/fullattention/training quality"},
        "file_sha256": {str(x["path"] / name): sha(x["path"] / name) for x in (a,b)
            for name in ("job.json", "receipt.json", "launch.json", "worker/result.json", "worker/quality.json")
            if (x["path"] / name).exists()}}
    if not all(completed(x) for x in (a,b)):
        report.update(status="INCOMPLETE_PAIR_NO_MATCHED_QUALITY_OR_SPEED_CLAIM",
            available_quality=[x["quality"] for x in (a,b)],
            complete_single_run_training=[x["result"].get("measured_loop") if x["result"] else None for x in (a,b)],
            limit="Failed/incomplete control retained. Candidate-only NLL/throughput cannot establish matched improvement or equivalent-quality speed.")
        return report
    ra, rb, ja, jb = a["result"], b["result"], a["job"], b["job"]
    for item in (a,b):
        command, result = item["job"]["command"], item["result"]
        def value(flag):
            return command[command.index("--"+flag)+1]
        for flag in ("model","attention","softmax","activation-storage","assignment","checkpoint-cache"):
            if result[flag.replace("-","_")] != value(flag):
                raise ValueError("Worker settings do not match frozen dispatch")
        pins = item["job"]["source_sha256"]
        if result["inputs_sha256"] != pins[value("inputs")] or any(
            q["inputs_sha256"] != value("quality-inputs-sha256") for q in item["quality"].values()):
            raise ValueError("Training/heldout SHA differs from frozen dispatch")
    if ra["model"] == "e2b":
        if (ra["softmax"],ra["checkpoint_cache"],rb["softmax"],rb["checkpoint_cache"]) != ("torch","none","window_pointer_av_4090","mlp_window_capacity"):
            raise ValueError("Expected native and pointer/cache E2B roles")
    elif ra["model"] == "31b":
        if (ra["native_prepared_cache"],rb["native_prepared_cache"]) != ("mirror","gpu_only"):
            raise ValueError("Expected mirror and gpu_only31B roles")
    else:
        raise ValueError("Unsupported SFT model cohort")
    identity = ("model","precision","world_size","lora_rank","lora_alpha","model_config_sha256", "checkpoint_header_sha256", "checkpoint_bytes", "huggingface_revision", "torch", "transformers", "uuids", "inputs_sha256", "input_helper_sha256", "measurement_scope", "assignment", "attention", "activation_storage", "source_sha256")
    if any(k not in x for x in (ra,rb) for k in identity if k != "huggingface_revision"):
        raise ValueError("Missing required model/input/runtime identity")
    if any(ra.get(k) != rb.get(k) for k in identity) or ra["world_size"] != 6 or any(x["diagnostic_timing"] for x in (ra,rb)):
        raise ValueError("Model/input/runtime/device/timing cohort is not matched")
    if ja["source_sha256"] != jb["source_sha256"] or ja["protocol"] != jb["protocol"]:
        raise ValueError("Runtime source pins or trajectory protocol differ")
    margin = ja["evaluation_budget"]["quality_margin_nats_per_token"]
    if margin != .01 or jb["evaluation_budget"]["quality_margin_nats_per_token"] != margin:
        raise ValueError("Predeclared0.01-nat quality margin changed")
    for x in (ra,rb):
        if not x["trajectory"] or len(x["aggregate"]) != 6 or x["measured_loop"]["updates"] != 6 or len(x["per_rank"]) != 6 or any(len(r["rows"]) != 7 for r in x["per_rank"]):
            raise ValueError("Six continuous changing updates required")
    if [r["initial_adapter_sha256"] for r in ra["per_rank"]] != [r["initial_adapter_sha256"] for r in rb["per_rank"]]:
        raise ValueError("Initial adapter state differs")
    if any(ra["aggregate"][i][key] != rb["aggregate"][i][key] for i in range(6)
           for key in ("batch_index","batch_sha256","input_tokens","target_tokens","useful_model_training_flops_estimate")):
        raise ValueError("Per-update input/mask/work schedule differs")
    qa, qb = a["quality"], b["quality"]
    for x in (a,b):
        verify_quality(x["quality"])
        if x["quality"] != x["result"]["heldout_quality"]:
            raise ValueError("Quality standalone/result receipts disagree")
    if any(qa[k]["inputs_sha256"] != qb[k]["inputs_sha256"] for k in qa):
        raise ValueError("Heldout fixture changed")
    native_initial, candidate_initial = [q["initial"]["score"]["nll"] for q in (qa,qb)]
    fa, fb = [q["update6"]["score"] for q in (qa,qb)]
    bound = bootstrap(fa["per_repo"], fb["per_repo"], samples=samples)
    delta = fb["nll"] - fa["nll"]
    point_pass, upper_pass = delta <= margin, bound["upper95_nats_per_token"] <= margin
    outcome = "PILOT_NLL_NONINFERIORITY_SUPPORTED" if point_pass and upper_pass else "PILOT_NLL_POINT_ESTIMATE_EXCEEDS_MARGIN" if not point_pass else "PILOT_NLL_MARGIN_UNCERTAINTY_INCONCLUSIVE"
    def tails(key):
        return sorted([{"group": name,"native_nll": row["nll"],"candidate_nll": fb[key][name]["nll"],
            "delta_nats": fb[key][name]["nll"] - row["nll"],"target_tokens": row["target_tokens"]}
            for name,row in fa[key].items()],key=lambda x:x["delta_nats"],reverse=True)
    loops = [r["measured_loop"] for r in (ra,rb)]
    performance = {"native": loops[0],"candidate": loops[1],
        "throughput_change_pct":100*(loops[1]["input_tokens_per_second"]/loops[0]["input_tokens_per_second"]-1),
        "training_time_change_pct":100*(loops[1]["seconds"]/loops[0]["seconds"]-1),
        "training_energy_change_pct":100*(loops[1]["joules"]/loops[0]["joules"]-1) if all(l["joules"] is not None for l in loops) else None,
        "joules_per_input_token":[l["joules"]/l["input_tokens"] if l["joules"] is not None else None for l in loops],
        "joules_per_target_token":[l["joules"]/l["target_tokens"] if l["joules"] is not None else None for l in loops]}
    diagnostics = {"training_loss_max_absolute_difference":max(abs(x["loss"]-y["loss"]) for x,y in zip(ra["aggregate"],rb["aggregate"])),
        "all_update_gradient_hashes_equal":all([row["gradient_sha256"] for row in x["rows"][1:]]==[row["gradient_sha256"] for row in y["rows"][1:]] for x,y in zip(ra["per_rank"],rb["per_rank"])),
        "full_adapter_file_SHA256":[sha(x["path"]/"worker/adapters.full.safetensors") for x in (a,b)],
        "scope":"Implementation diagnostics only; different trained weights/hashes are not automatic quality failure"}
    report.update(status=outcome, matched_identity_fields=list(identity),quality_margin_nats_per_token=margin,
        initial_native_nll=native_initial,initial_candidate_nll=candidate_initial,
        initial_score_difference_diagnostic=candidate_initial-native_initial,
        final_native_nll=fa["nll"],final_candidate_nll=fb["nll"],final_delta_nats_per_token=delta,
        point_within_margin=point_pass,one_sided_upper95_within_margin=upper_pass,repo_bootstrap=bound,
        per_repo=tails("per_repo"),per_task=tails("per_task"),per_family=tails("per_family"),
        first_observed_equivalent_quality=observed_target(native_initial,fa["nll"],fb["nll"],margin,*loops,candidate_initial=candidate_initial),
        performance=performance,implementation_diagnostics=diagnostics,
        stages=[stage_energy(x["result"],x["quality"]) for x in (a,b)],
        pipeline_wall_seconds=[x["receipt"]["wall_seconds"] for x in (a,b)],
        pair_pipeline_wall_seconds=sum(x["receipt"]["wall_seconds"] for x in (a,b)),
        planning_budget={"pair_wall_limit_seconds":ja["evaluation_budget"]["pair_wall_seconds_max"],
            "pair_wall_within_limit":sum(x["receipt"]["wall_seconds"] for x in (a,b))<=ja["evaluation_budget"]["pair_wall_seconds_max"],
            "pair_GPU_energy_planning_ceiling_J":ja["evaluation_budget"]["pair_GPU_energy_planning_ceiling_J"],
            "scope":"Energy ceiling is prospective planning; complete pipeline board energy unavailable. Failed earlier attempts are retained separately, not silently erased."},
        resource_cap_differences={k:[ja[k],jb[k]] for k in ("max_gpu_memory_mib","max_ram_gib","timeout_seconds") if ja[k]!=jb[k]},
        limits=["Pilot first-assistant teacher-forced holdout NLL; no external repair quality or convergence claim.",
                "No automatic promotion from loss/speed alone; root reviews precision/state/runtime/quality scopes.",
                "Only one matched training seed; repository resampling is not model replication.",
                "Complete pipeline board energy unmeasured; observed stages omit bookkeeping/export gaps."])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native",type=Path);parser.add_argument("candidate",type=Path)
    parser.add_argument("--output",type=Path,required=True);parser.add_argument("--samples",type=int,default=10000)
    args=parser.parse_args()
    result=analyze(args.native.resolve(),args.candidate.resolve(),samples=args.samples)
    with args.output.open("x") as stream:
        json.dump(result,stream,indent=2);stream.write("\n")
    print(json.dumps({"output":str(args.output.resolve()),"sha256":sha(args.output),"status":result["status"]}))


if __name__=="__main__":
    main()
