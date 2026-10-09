"""Stdlib SFT quality reader v2: archived varying protocol and local state proof."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import struct

import analyze_sft_quality_pair_v1 as v1
from analyze_sft_quality_pair_v1 import (sha, read, bootstrap, observed_target,
    load_job, completed, stage_energy, verify_quality)

V1_SHA = "c0cf8454d238d2effac3463f88ac24d67de522e4b925950221b1c54468127693"
SCHEDULE_SHA = "2913f670ef424ce538fb112f8ade1304327c5cbe125d08fedec438988440cc5f"


def argument(command, flag):
    name = "--" + flag
    if command.count(name) != 1:
        raise ValueError("Missing/duplicate required flag: " + name)
    index = command.index(name)
    if index + 1 == len(command) or command[index + 1].startswith("--"):
        raise ValueError("Required flag lacks value: " + name)
    return command[index + 1]


def derive_protocol(item):
    job, command = item["job"], item["job"]["command"]
    if argument(command,"repeats") != "6" or any(command.count("--"+flag) != 1
            for flag in ("trajectory","export-adapters")):
        raise ValueError("Six continuous updates and adapter export flags required")
    if argument(command,"assignment") != "original" or job["gpus"] != list(range(6)):
        raise ValueError("Original six-rank example schedule required")
    path = argument(command,"inputs")
    pins = job["source_sha256"]
    if path not in pins:
        raise ValueError("Frozen fixture pin missing")
    archive = item["path"] / "sources" / pins[path]
    if sha(archive) != pins[path]:
        raise ValueError("Frozen fixture changed")
    fixture = read(archive)
    helper_pins = [digest for name,digest in pins.items() if name.endswith("/varying_input.py")]
    if helper_pins != [SCHEDULE_SHA] or fixture.get("format") != "sft_varying_batches_v1" or len(fixture.get("batches",[])) != 6:
        raise ValueError("Pinned six-batch schedule contract required")
    batches, instances, hashes = fixture["batches"], [], []
    for index,batch in enumerate(batches):
        if batch.get("batch_index") != index or len(batch["examples"]) != 6:
            raise ValueError("Batch index/global microbatch changed")
        for example in batch["examples"]:
            ids,start = example["input_ids"],example["loss_start"]
            if not 0 < start < len(ids) or len(ids)-start != example["target_tokens"] or not all(type(t) is int and t >= 0 for t in ids):
                raise ValueError("Frozen supervised token mask changed")
            if argument(command,"model") == "31b" and len(ids) > 2048:
                raise ValueError("31B short-trajectory context bound changed")
            instances.append(example["source"]["instance_id"])
        if any(batch[key] != sum(len(e["input_ids"]) if key == "global_input_tokens" else e["target_tokens"] for e in batch["examples"])
               for key in ("global_input_tokens","global_target_tokens")):
            raise ValueError("Frozen batch token totals changed")
        hashes.append(hashlib.sha256(json.dumps(batch,sort_keys=True,separators=(",",":")).encode()).hexdigest())
    if len(set(instances)) != 36:
        raise ValueError("Frozen instances are not36 distinct training examples")
    scope = {"fixture_format":"sft_varying_batches_v1","workload":"external masked-assistant SFT",
        "state_protocol":"separate first-batch warmup, restore initial adapters/AdamW before update1, then continuous AdamW",
        "warmup_batch_index":0,"measured_batch_indices":list(range(6)),"batch_sha256":hashes,
        "batch_digest_encoding":"SHA256 of canonical sorted-key compact JSON",
        "objective":"sum of all supervised-token losses divided by each current global batch target count",
        "quality_scope":"changing-batch numerical trajectory diagnostic; no validation accuracy or convergence claim"}
    heldout = argument(command,"quality-inputs")
    if pins.get(heldout) != argument(command,"quality-inputs-sha256"):
        raise ValueError("Frozen heldout pin differs from launch")
    result = item.get("result")
    if result is not None:
        if result["inputs_sha256"] != pins[path] or result["input_helper_sha256"] != SCHEDULE_SHA or result["measurement_scope"] != scope or not result["trajectory"] or not result["full_adapter_export"]:
            raise ValueError("Measured state/schedule differs from frozen BatchSchedule contract")
        if len(result["aggregate"]) != 6 or len(result["per_rank"]) != 6:
            raise ValueError("Measured schedule incomplete")
        for rank,observed in enumerate(result["per_rank"]):
            if observed["rank"] != rank or len(observed["rows"]) != 7:
                raise ValueError("Missing/changed rank row schedule")
            for repetition,row in enumerate(observed["rows"]):
                index = 0 if repetition == 0 else repetition-1
                batch,example = batches[index],batches[index]["examples"][rank]
                expected = {"repetition":repetition,"warmup":repetition==0,"batch_index":index,
                    "batch_sha256":hashes[index],"global_input_tokens":batch["global_input_tokens"],
                    "global_target_tokens":batch["global_target_tokens"],"input_tokens":len(example["input_ids"]),
                    "target_tokens":example["target_tokens"],"optimizer_step":max(1,repetition)}
                if any(row.get(k) != value for k,value in expected.items()) or row["profiled"]:
                    raise ValueError("Measured rows differ from frozen masks/order/Adam schedule")
                if not math.isfinite(row["adapter_grad_norm"]) or row["adapter_grad_norm"] <= 0 or (repetition >= 2 and row["nonzero_lora_a_gradient_count"] <= 0):
                    raise ValueError("Missing finite gradients/nonzero LoRA A continuous update")
        totals={key:sum(b[key] for b in batches) for key in ("global_input_tokens","global_target_tokens")}
        for index,row in enumerate(result["aggregate"]):
            if any(row[k] != value for k,value in {"repetition":index+1,"batch_index":index,
                    "batch_sha256":hashes[index],"input_tokens":batches[index]["global_input_tokens"],
                    "target_tokens":batches[index]["global_target_tokens"]}.items()):
                raise ValueError("Aggregate rows differ from frozen schedule")
        if any(result["measured_loop"][k] != value for k,value in {"updates":6,
                "input_tokens":totals["global_input_tokens"],"target_tokens":totals["global_target_tokens"]}.items()):
            raise ValueError("Measured-loop counts differ from frozen fixture")
    return {"scope":scope,"training_inputs_sha256":pins[path],"heldout_inputs_sha256":pins[heldout],
        "input_tokens":sum(b["global_input_tokens"] for b in batches),
        "target_tokens":sum(b["global_target_tokens"] for b in batches),
        "derivation":"Verified frozen archived fixture + explicit CLI repeats6/trajectory/export + per-rank/aggregate measured rows; missing top-level manifest protocol is not inferred from filenames"}


def safetensors_header(path):
    with path.open("rb") as stream:
        size = int.from_bytes(stream.read(8),"little")
        if not 0 < size <= 16*2**20:
            raise ValueError("Invalid/bounded safetensors header required")
        header = json.loads(stream.read(size))
    return {key:value for key,value in header.items() if key != "__metadata__"},8+size


def verify_export(item):
    result,worker = item["result"],item["path"]/"worker"
    full_header,_ = safetensors_header(worker/"adapters.full.safetensors")
    proofs=[]
    for rank,observed in enumerate(result["per_rank"]):
        metadata_path,tensor_path = worker/f"rank{rank}.training-state.json",worker/f"rank{rank}.training-state.safetensors"
        metadata = read(metadata_path)
        header,offset = safetensors_header(tensor_path)
        if metadata["format"] != "sft_local_adapter_adam_state_v1" or metadata["rank"] != rank or metadata["world_size"] != 6 or metadata["full_adapter_file"] != "adapters.full.safetensors" or metadata["parameter_names"] != observed["parameter_names"] or set(header) != set(metadata["tensors"]):
            raise ValueError("Local adapter/Adam export metadata mismatch")
        distributed=0;steps=[]
        with tensor_path.open("rb") as stream:
            for key,record in metadata["tensors"].items():
                value=header[key]
                if record["parameter_name"] not in metadata["parameter_names"] or "lora_" not in record["parameter_name"] or value["shape"] != record["local_shape"]:
                    raise ValueError("Export includes base weights or incompatible local geometry")
                if record["distributed"]:
                    if record["mesh_ranks"] != list(range(6)) or record["mesh_coordinate"] != [rank] or not record["placements"]:
                        raise ValueError("DTensor shard mesh metadata mismatch")
                if key.startswith("parameter_"):
                    distributed += int(record["distributed"])
                    if full_header[record["parameter_name"]]["shape"] != record["global_shape"]:
                        raise ValueError("Gathered adapter global geometry mismatch")
                if record.get("optimizer_key") == "step":
                    start,end = value["data_offsets"]
                    if value["shape"] != [] or value["dtype"] != "F32" or end-start != 4:
                        raise ValueError("Unexpected Adam scalar step encoding")
                    stream.seek(offset+start);steps.append(struct.unpack("<f",stream.read(4))[0])
        if set(full_header) != set(metadata["parameter_names"]) or len(steps) != len(metadata["parameter_names"]) or any(step != 6 for step in steps):
            raise ValueError("Final adapter coverage/Adamstep6 export incomplete")
        if result["model"] == "31b" and distributed == 0:
            raise ValueError("31B local DTensor adapter metadata required")
        proofs.append({"rank":rank,"local_distributed_parameter_count":distributed,"adapter_count":len(metadata["parameter_names"]),
            "all_exported_Adam_steps":6,"metadata_sha256":sha(metadata_path),"local_tensor_sha256":sha(tensor_path),
            "finite_state_scope":"Pinned exporter checks finite local adapter/Adam tensors; reader verifies geometry/header/scalar steps without loading weights"})
    return proofs


def analyze(native_path, candidate_path, *, samples=10000, completion_check=None):
    if sha(Path(v1.__file__)) != V1_SHA:
        raise ValueError("Shared v1 statistical reader source changed")
    a, b = load_job(native_path), load_job(candidate_path)
    report = {"kind": "sft_quality_pair_analysis_v2", "created_utc": datetime.now(timezone.utc).isoformat(),
        "analysis_source_sha256": sha(Path(__file__)), "shared_stats_source_sha256": V1_SHA, "native": str(native_path), "candidate": str(candidate_path),
        "receipts": [x["receipt"] for x in (a, b)], "automatic_promotion": False,
        "prior_component_evidence": {"path": str(Path(__file__).with_name("fp64-contraction-sampled-interpretation-v1.json")),
            "scope": "Represented-input sampled component arithmetic evidence; separate from heldout/fullattention/training quality"},
        "file_sha256": {str(x["path"] / name): sha(x["path"] / name) for x in (a,b)
            for name in ("job.json", "receipt.json", "launch.json", "worker/result.json", "worker/quality.json")
            if (x["path"] / name).exists()}}
    admitted = [completed(x) or (completion_check(x) if completion_check else False) for x in (a,b)]
    report["measurement_admission"] = [{"process_completed_normally": completed(x),
        "retained_output_admitted": bool(ok)} for x,ok in zip((a,b),admitted)]
    if not all(admitted):
        report.update(status="INCOMPLETE_PAIR_NO_MATCHED_QUALITY_OR_SPEED_CLAIM",
            available_quality=[x["quality"] for x in (a,b)],
            complete_single_run_training=[x["result"].get("measured_loop") if x["result"] else None for x in (a,b)],
            limit="Failed/incomplete control retained. Candidate-only NLL/throughput cannot establish matched improvement or equivalent-quality speed.")
        return report
    ra, rb, ja, jb = a["result"], b["result"], a["job"], b["job"]
    protocols = [derive_protocol(x) for x in (a,b)]
    if protocols[0] != protocols[1]:
        raise ValueError("Derived training/heldout protocol differs")
    if ja.get("protocol") != jb.get("protocol"):
        raise ValueError("Declared optional manifest protocols differ")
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
        if (ra["native_prepared_cache"],ra["native_host_input_cache"],rb["native_prepared_cache"],rb["native_host_input_cache"]) != ("mirror","none","gpu_only","layer"):
            raise ValueError("Expected mirror/none and gpu_only/layer31B roles")
        for item in (a,b):
            for flag in ("native-prepared-cache","native-host-input-cache"):
                if item["result"][flag.replace("-","_")] != argument(item["job"]["command"],flag):
                    raise ValueError("31B cache roles differ from launch")
    else:
        raise ValueError("Unsupported SFT model cohort")
    identity = ("model","precision","world_size","lora_rank","lora_alpha","model_config_sha256", "checkpoint_header_sha256", "checkpoint_bytes", "huggingface_revision", "torch", "transformers", "uuids", "inputs_sha256", "input_helper_sha256", "measurement_scope", "assignment", "attention", "activation_storage", "source_sha256")
    if any(k not in x for x in (ra,rb) for k in identity if k != "huggingface_revision"):
        raise ValueError("Missing required model/input/runtime identity")
    if any(ra.get(k) != rb.get(k) for k in identity) or ra["world_size"] != 6 or any(x["diagnostic_timing"] for x in (ra,rb)):
        raise ValueError("Model/input/runtime/device/timing cohort is not matched")
    if ja["source_sha256"] != jb["source_sha256"]:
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
    report.update(status=outcome, derived_protocol=protocols[0], declared_protocol_present=["protocol" in x for x in (ja,jb)],
        export_state_metadata=[verify_export(x) for x in (a,b)], matched_identity_fields=list(identity),quality_margin_nats_per_token=margin,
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
