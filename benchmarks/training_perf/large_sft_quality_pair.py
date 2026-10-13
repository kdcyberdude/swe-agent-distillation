"""Read closed, source-pinned native/fused three-update large SFT pilots.

The repository-paired bootstrap policy is fixed before either training run.
This short held-out NLL endpoint cannot establish longer-run training quality.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random

POLICY = dict(bootstrap_unit="repository", one_sided_confidence=0.95,
    bootstrap_samples=10000, bootstrap_seed=7, maximum_nll_delta_nats_per_target=0.01,
    maximum_upper_confidence_delta_nats_per_target=0.01, fixture_examples=44,
    fixture_repositories=23, fixture_target_tokens=2850)
TRAINING = dict(updates=3, loss_absolute_difference_max=0.02,
                preclip_norm_relative_difference_max=0.05)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def paired_bootstrap(native, fused):
    """Resample paired repositories, retaining each draw's token weighting."""
    require(native and native.keys() == fused.keys(), "Paired repository identities differ")
    differences, tokens = [], []
    for repo in sorted(native):
        a, b = native[repo], fused[repo]
        require(type(a["target_tokens"]) is int and a["target_tokens"] > 0
                and a["target_tokens"] == b["target_tokens"], "Paired repository target counts differ")
        require(all(math.isfinite(row["nll_sum"]) and row["nll_sum"] >= 0 for row in (a, b)),
                "Finite nonnegative repository NLL required")
        differences.append(b["nll_sum"] - a["nll_sum"])
        tokens.append(a["target_tokens"])
    rng = random.Random(POLICY["bootstrap_seed"])
    samples = []
    for _ in range(POLICY["bootstrap_samples"]):
        indices = [rng.randrange(len(tokens)) for _ in tokens]
        samples.append(math.fsum(differences[i] for i in indices) / sum(tokens[i] for i in indices))
    samples.sort()
    position = (len(samples) - 1) * POLICY["one_sided_confidence"]
    lower = math.floor(position)
    upper = samples[lower] + (samples[math.ceil(position)] - samples[lower]) * (position - lower)
    point = math.fsum(differences) / sum(tokens)
    return dict(delta_nats_per_target=point, upper_one_sided_95pct=upper,
        passed=point <= POLICY["maximum_nll_delta_nats_per_target"]
            and upper <= POLICY["maximum_upper_confidence_delta_nats_per_target"],
        policy=POLICY, repositories=len(tokens), target_tokens=sum(tokens),
        interval_scope="Held-out repository sampling only; one training trajectory per attention implementation")


def aggregate_quality(quality, fixture, training):
    examples = fixture["examples"]
    require(fixture["format"] == "sft_quality_eval_v1" and fixture["role"] == "evaluation_only"
            and len(examples) == POLICY["fixture_examples"]
            and len({e["example_id"] for e in examples}) == len(examples)
            and len({e["source"]["repo"] for e in examples}) == POLICY["fixture_repositories"],
            "Original disjoint 44-example, 23-repository held-out fixture required")
    for key in ("repo", "instance_id"):
        heldout = {e["source"][key] for e in examples}
        trained = {e["source"][key] for e in training["examples"]}
        require(heldout and trained and all(isinstance(x, str) and x for x in heldout | trained)
                and not heldout & trained, "Held-out/training source overlap or missing " + key)
    for example in examples:
        require(example["evaluation_only"] is True and 0 < example["loss_start"] < len(example["input_ids"])
                and example["target_tokens"] == len(example["input_ids"]) - example["loss_start"]
                and all(type(token) is int and token >= 0 for token in example["input_ids"]),
                "Held-out tokens or target mask changed")
    masked = [{key: e[key] for key in ("input_ids", "loss_start", "target_tokens")} for e in examples]
    require(fixture["tokens_and_masks_sha256"] == hashlib.sha256(json.dumps(masked,
                sort_keys=True, separators=(",", ":")).encode()).hexdigest()
            and fixture["global_input_tokens"] == sum(len(e["input_ids"]) for e in examples)
            and fixture["global_target_tokens"] == sum(e["target_tokens"] for e in examples) == 2850
            and fixture["unique_instances"] == len({e["source"]["instance_id"] for e in examples}),
            "Held-out fixture counts or token-mask digest differ")
    ranks = quality["per_rank"]
    require(len(ranks) == 6 and {r["rank"] for r in ranks} == set(range(6))
            and all(r["training_state_preserved"] is True for r in ranks),
            "Six preserved-state held-out rank receipts required")
    records = [row for rank in ranks for row in rank["records"]]
    require(len(records) == 48 and {r["evaluation_index"] for r in records} == set(range(48)),
            "Missing or duplicate held-out physical calls")
    for rank in ranks:
        for row in rank["records"]:
            index = row["evaluation_index"]
            padding = index >= len(examples)
            example = examples[0] if padding else examples[index]
            require(row["rank"] == rank["rank"] == index % 6 and row["padding"] is padding
                    and row["example_id"] == example["example_id"]
                    and row["instance_id"] == example["source"]["instance_id"]
                    and row["repo"] == example["source"]["repo"] and row["family"] == example["family"]
                    and row["physical_target_tokens"] == example["target_tokens"]
                    and row["target_tokens"] == (0 if padding else example["target_tokens"])
                    and row["input_tokens"] == (0 if padding else len(example["input_ids"]))
                    and math.isfinite(row["nll_sum"]) and row["nll_sum"] >= 0
                    and (not padding or row["nll_sum"] == 0), "Held-out record differs from pinned fixture")
    real = [row for row in records if not row["padding"]]

    def total(rows):
        count = sum(r["target_tokens"] for r in rows)
        nll = math.fsum(r["nll_sum"] for r in rows)
        return dict(target_tokens=count, nll_sum=nll, nll=nll/count)

    score = dict(**total(real), input_tokens=sum(r["input_tokens"] for r in real),
                 real_examples=44, physical_forward_calls=48, padding_forward_calls=4)
    for source, key in (("repo", "per_repo"), ("instance_id", "per_task"), ("family", "per_family")):
        score[key] = {value: total([r for r in real if r[source] == value])
                      for value in sorted({r[source] for r in real})}
    score["macro_task_nll"] = math.fsum(x["nll"] for x in score["per_task"].values()) / len(score["per_task"])
    require(all(quality["score"][key] == value for key, value in score.items()),
            "Saved held-out summary differs from retained record aggregation")
    return score


def load_job(directory, attention):
    job = Path(directory).resolve()
    output = job / "worker"
    evidence = {}

    def read(path):
        require(path.is_file() and path.stat().st_size <= 32 * 2**20, "Missing or oversized metadata: " + str(path))
        evidence[str(path)] = sha(path)
        return json.loads(path.read_text())

    manifest, launch, receipt = (read(job / name) for name in ("job.json", "launch.json", "receipt.json"))
    require(receipt.get("exit_code") == 0 and receipt.get("finished_utc"), "Successfully closed queue job required")
    pins = manifest["source_sha256"]
    require(manifest["gpus"] == launch["gpus"] == list(range(6))
            and launch["job_sha256"] == sha(job / "job.json") and pins == launch["source_sha256"],
            "All-six queue manifest and launch source pins differ")
    for name, digest in pins.items():
        require(sha(job / "sources" / digest) == digest, "Retained source digest differs: " + name)
    inner = read(output / "launch.json")
    plan = read(job / "sources" / inner["plan_sha256"])
    require(plan["job_label"] == manifest["label"] and Path(plan["queue_directory"]).resolve() == job
            and Path(plan["artifact_directory"]).resolve() == output.resolve()
            and pins[plan["plan_path"]] == inner["plan_sha256"]
            and plan["GPU_UUIDs"] == launch["uuids"] and len(set(plan["GPU_UUIDs"])) == 6
            and all(pins.get(path) == digest for path, digest in plan["source_sha256"].items()),
            "Actual plan, directory, GPU UUID or source-pin join failed")
    require(plan["mode"] == "pilot" and plan["attention"] == attention and plan["updates"] == 3
            and plan["minimum_seconds"] == 0 and plan["capture_local_gradients"] is True
            and plan["operation"]["learning_rate"] == 1e-5 and plan["operation"]["gradient_clip"] == 1.0,
            "Declared three-update pilot and original lr/clip contract required")
    own_pin = [digest for name, digest in pins.items() if Path(name).name == Path(__file__).name]
    policy_pin = [digest for name, digest in pins.items() if Path(name).name == "training_qualification_plan.json"]
    require(own_pin == [sha(__file__)] and len(policy_pin) == 1, "Reader and training policy must be pinned before launch")
    declared = read(job / "sources" / policy_pin[0])
    require(declared["declared_before_training"] is True and declared["updates"] == TRAINING["updates"]
            and declared["quality_pair_policy"] == POLICY
            and declared["training_screen"]["global_loss_absolute_difference_max"] == TRAINING["loss_absolute_difference_max"]
            and declared["training_screen"]["preclip_gradient_norm_relative_difference_max"] == TRAINING["preclip_norm_relative_difference_max"]
            and declared["training_screen"]["require_finite"] is True
            and declared["training_screen"]["require_nonzero_lora_A_after_update1"] is True,
            "Immutable predeclared training/quality policy changed")
    summary = read(output / "summary.json")
    require(summary["passed"] is True and summary["plan_sha256"] == inner["plan_sha256"]
            and summary["mode"] == "pilot" and summary["attention"] == attention and summary["updates"] == 3,
            "Successful controller with exactly three measured updates required")
    fixture = plan["quality_fixture"]
    require(pins.get(fixture["path"]) == fixture["sha256"] and plan["inputs"] in pins,
            "Training inputs and held-out fixture must be archived in launch pins")
    quality = read(output / "quality.json")
    require(quality["attention"] == "gemma_tiled_efficient_training_v8"
            and quality["inputs_sha256"] == fixture["sha256"] and quality["training_inputs_sha256"] == pins[plan["inputs"]],
            "Actual scoring input identities differ from pinned fixtures")
    score = aggregate_quality(quality, read(job / "sources" / fixture["sha256"]),
                              read(job / "sources" / pins[plan["inputs"]]))
    ranks, observers, states, gradients = [], [], [], []
    for rank in range(6):
        native = read(output / f"rank{rank}.result.json")
        rows = read(output / f"rank{rank}.json")
        require(rows["rank"] == native["rank"] == rank and rows["rows"] == native["rows"]
                and native["optimizer_steps"] == 3 and native["all220_LoRA_gradients"] is True
                and native["cleanup_complete"] is True and native["raw_gathers"] == 480,
                "Completed all220-parameter trajectory and reset warmup required")
        require(len(native["rows"]) == 4 and native["rows"][0]["warmup"] is True,
                "Exactly one reset warmup and three measured rows required")
        for update, row in enumerate(native["rows"][1:], 1):
            require(row["warmup"] is False and row["optimizer_step"] == update and row["raw_gathers"] == 120
                    and row["input_tokens"] == plan["operation"]["actual_tokens"][rank]
                    and row["target_tokens"] == native["arithmetic"]["supervised_tokens"]
                    and row["completion"]["stable_trainable_tensors"] == 220
                    and row["completion"]["full60"] is True
                    and row["gradient_sync"]["parameters"] == 220 and row["gradient_sync"]["world_size"] == 6
                    and row["gradient_sync"]["gradient_divisor"] == row["gradient_sync"]["loss_world_size_scale"] == 6,
                    "Measured data, update, full60/all220 or distributed gradient contract differs")
            require(all(math.isfinite(row[key]) for key in ("global_loss_contribution", "adapter_grad_norm"))
                    and row["adapter_grad_norm"] > 0, "Finite measured loss and positive preclip norm required")
        state = read(output / f"rank{rank}.training-state.json")
        require(state["format"] == "sft_local_adapter_adam_state_v1" and state["rank"] == rank
                and state["world_size"] == 6 and len(state["parameter_names"]) == len(set(state["parameter_names"])) == 220,
                "Exported all220 adapter/Adam metadata required")
        for index, name in enumerate(state["parameter_names"]):
            parameter = state["tensors"][f"parameter_{index}"]
            require("lora_" in name and parameter["parameter_name"] == name and 32 in parameter["global_shape"]
                    and all(state["tensors"][f"optimizer_{index}_{key}"]["optimizer_key"] == key
                            for key in ("step", "exp_avg", "exp_avg_sq")), "Original rank32 LoRA and Adam export required")
        payload = output / f"rank{rank}.training-state.safetensors"
        require(payload.is_file() and payload.stat().st_size > 8, "Missing exported adapter/Adam payload")
        evidence[str(payload)] = sha(payload)
        states.append(state)
        local = []
        for update in range(1, 4):
            record = read(output / f"rank{rank}.update{update}.local_gradients.json")
            require(record["rank"] == rank and record["update"] == update
                    and [r["name"] for r in record["parameters"]] == state["parameter_names"]
                    and all(all(math.isfinite(r[k]) for k in ("mean", "rms", "maximum_absolute", "nonzero_fraction"))
                            and r["rms"] >= 0 and r["maximum_absolute"] >= 0 and 0 <= r["nonzero_fraction"] <= 1
                            for r in record["parameters"]), "Complete finite raw local-gradient summaries required")
            local.append(record)
        gradients.append(local)
        observer_path = output / f"rank{rank}.SFT600-observer.json"
        if observer_path.exists():
            value = read(observer_path)
            from large_sft_readout import validate_observer
            helper = Path(__file__).with_name("large_sft_readout.py")
            require([digest for name, digest in pins.items() if Path(name).name == helper.name] == [sha(helper)],
                    "Query600 validation helper must match its prelaunch source pin")
            complete = validate_observer(value, native, native["rows"], rank, plan)
            observers.append(dict(rank=rank, operation_records_complete=complete,
                capture_complete600=value["capture_complete"], common_start_ns=value["common_start_ns"],
                ingress=value["ingress"], source_sha256=evidence[str(observer_path)]))
        ranks.append(native)
    require(len({r["original_adapter_sha256"] for r in ranks}) == 1
            and len({r["postupdate_adapter_sha256"] for r in ranks}) == 1
            and ranks[0]["original_adapter_sha256"] != ranks[0]["postupdate_adapter_sha256"]
            and sum(r["arithmetic"]["supervised_tokens"] for r in ranks) == plan["operation"]["global_target_tokens"],
            "Replicated initial/final adapter identity or global target count differs")
    return dict(job=str(job), plan=plan, source_sha256=pins, policy_sha256=policy_pin[0], score=score,
                attention=quality["attention"], ranks=ranks, states=states, gradients=gradients,
                query600=observers, evidence_sha256=evidence)


def compare(native, fused):
    a, b = native["plan"], fused["plan"]
    require(a["attention"] == "native" and b["attention"] == "fused", "Native control and fused candidate roles required")
    for key in ("checkpoint_identity", "operation", "updates", "quality_fixture", "GPU_UUIDs"):
        require(a[key] == b[key], "Matched pair differs in " + key)
    require(native["policy_sha256"] == fused["policy_sha256"]
            and native["attention"] == fused["attention"]
            and native["source_sha256"][a["inputs"]] == fused["source_sha256"][b["inputs"]]
            and native["ranks"][0]["original_adapter_sha256"] == fused["ranks"][0]["original_adapter_sha256"],
            "Matched policy, common-native scorer, training input or initial adapter identity differs")
    python_pins = lambda run: {p: v for p, v in run["source_sha256"].items() if p.endswith(".py")}
    require(python_pins(native) == python_pins(fused) and native["states"] == fused["states"],
            "Matched Python sources or exported LoRA/Adam geometry differs")
    training = []
    deviations = []
    for update in range(1, 4):
        ar, br = ([r["rows"][update] for r in run["ranks"]] for run in (native, fused))
        losses = [math.fsum(r["global_loss_contribution"] for r in rows) for rows in (ar, br)]
        norms = [rows[0]["adapter_grad_norm"] for rows in (ar, br)]
        require(all(all(r["adapter_grad_norm"] == norm for r in rows) for rows, norm in zip((ar, br), norms)),
                "Broadcast preclip norms disagree across ranks")
        loss_delta, norm_delta = abs(losses[1]-losses[0]), abs(norms[1]-norms[0])/norms[0]
        nonzero_a = update == 1 or all(r["nonzero_lora_a_gradient_count"] > 0 for r in ar + br)
        training.append(dict(update=update, native_loss=losses[0], fused_loss=losses[1],
            loss_absolute_difference=loss_delta, native_preclip_norm=norms[0], fused_preclip_norm=norms[1],
            preclip_norm_relative_difference=norm_delta, nonzero_LoRA_A_after_update1=nonzero_a,
            passed=loss_delta <= TRAINING["loss_absolute_difference_max"]
                and norm_delta <= TRAINING["preclip_norm_relative_difference_max"] and nonzero_a))
        for rank in range(6):
            for x, y in zip(native["gradients"][rank][update-1]["parameters"], fused["gradients"][rank][update-1]["parameters"]):
                scale = max(x["rms"], y["rms"])
                deviations.append(dict(rank=rank, update=update, parameter=x["name"],
                    rms_absolute_difference=abs(x["rms"]-y["rms"]),
                    rms_relative_difference=abs(x["rms"]-y["rms"])/scale if scale else 0,
                    native=x, fused=y))
    bootstrap = paired_bootstrap(native["score"]["per_repo"], fused["score"]["per_repo"])
    training_pass = all(step["passed"] for step in training)
    return dict(schema="large_sft_quality_pair_v1", native_job=native["job"], fused_job=fused["job"],
        matched_identity_verified=True, policy_sha256=native["policy_sha256"],
        native_nll=native["score"]["nll"], fused_nll=fused["score"]["nll"], heldout=bootstrap,
        per_repository={repo: dict(native=native["score"]["per_repo"][repo], fused=value,
            delta_nats_per_target=value["nll"]-native["score"]["per_repo"][repo]["nll"])
            for repo, value in fused["score"]["per_repo"].items()},
        training_screen=dict(passed=training_pass, policy=TRAINING, steps=training),
        short_endpoint_passed=training_pass and bootstrap["passed"],
        operation_numerical_qualification="Separate operation-oracle evidence required before promotion",
        training_quality_qualified=False, longer_training_quality_qualified=False,
        raw_gradient_diagnostics=dict(largest_rms_relative_differences=sorted(deviations,
            key=lambda r: r["rms_relative_difference"], reverse=True)[:24],
            largest_rms_absolute_differences=sorted(deviations,
                key=lambda r: r["rms_absolute_difference"], reverse=True)[:24],
            scope="Every local parameter retained; summaries cannot prove coordinatewise equality; large deviations require inspection"),
        final_adapter_sha256={name: run["ranks"][0]["postupdate_adapter_sha256"] for name, run in (("native", native), ("fused", fused))},
        query600={"native": native["query600"], "fused": fused["query600"]},
        evidence_sha256={**native["evidence_sha256"], **fused["evidence_sha256"]},
        scope="Three matched updates and common-native teacher-forced held-out NLL only; no broader SWE repair, long-run convergence, or time-to-fixed-quality claim")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--fused", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = compare(load_job(args.native, "native"), load_job(args.fused, "fused"))
    except (ValueError, KeyError, OSError, TypeError) as error:
        report = dict(schema="large_sft_quality_pair_v1", matched_identity_verified=False,
                      short_endpoint_passed=False, training_quality_qualified=False, error=str(error))
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({key: report[key] for key in ("matched_identity_verified", "short_endpoint_passed")}))
    raise SystemExit(0 if report["short_endpoint_passed"] else 1)


if __name__ == "__main__":
    main()
