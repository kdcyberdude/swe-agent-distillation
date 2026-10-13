import copy
import hashlib
import json
from pathlib import Path

import pytest

import large_sft_quality_pair as pair


def quality_fixture(delta=0):
    examples = [dict(example_id=f"example{i}", source=dict(repo=f"repo{i % 23}", instance_id=f"task{i}"),
                     family="family", evaluation_only=True, input_ids=[1] * (66 if i >= 10 else 65),
                     loss_start=1, target_tokens=65 if i >= 10 else 64) for i in range(44)]
    masked = [{key: e[key] for key in ("input_ids", "loss_start", "target_tokens")} for e in examples]
    fixture = dict(format="sft_quality_eval_v1", role="evaluation_only", examples=examples,
        global_input_tokens=2894, global_target_tokens=2850, unique_instances=44,
        tokens_and_masks_sha256=hashlib.sha256(json.dumps(masked, sort_keys=True,
                                                       separators=(",", ":")).encode()).hexdigest())
    per_rank = [dict(rank=rank, training_state_preserved=True, records=[]) for rank in range(6)]
    for index in range(48):
        padding = index >= 44
        e = examples[0] if padding else examples[index]
        per_rank[index % 6]["records"].append(dict(example_id=e["example_id"], **e["source"], family="family",
            rank=index % 6, evaluation_index=index, padding=padding, physical_target_tokens=e["target_tokens"],
            target_tokens=0 if padding else e["target_tokens"], input_tokens=0 if padding else len(e["input_ids"]),
            nll_sum=0 if padding else e["target_tokens"]*(2+delta)))
    real = [row for rank in per_rank for row in rank["records"] if not row["padding"]]
    import math
    def total(rows):
        tokens = sum(r["target_tokens"] for r in rows)
        nll = math.fsum(r["nll_sum"] for r in rows)
        return dict(target_tokens=tokens, nll_sum=nll, nll=nll/tokens)
    score = dict(**total(real), input_tokens=2894, real_examples=44, physical_forward_calls=48,
                 padding_forward_calls=4)
    for source, key in (("repo", "per_repo"), ("instance_id", "per_task"), ("family", "per_family")):
        score[key] = {v: total([r for r in real if r[source] == v]) for v in {r[source] for r in real}}
    score["macro_task_nll"] = math.fsum(r["nll"] for r in score["per_task"].values())/44
    return fixture, dict(per_rank=per_rank, score=score), dict(examples=[dict(source=dict(repo="train", instance_id="train1"))])


def test_repository_bootstrap_is_paired_token_weighted_and_deterministic():
    native = dict(a=dict(nll_sum=200, target_tokens=100), b=dict(nll_sum=2, target_tokens=1))
    fused = dict(a=dict(nll_sum=201, target_tokens=100), b=dict(nll_sum=1, target_tokens=1))
    result = pair.paired_bootstrap(native, fused)
    assert result == pair.paired_bootstrap(native, fused)
    assert result["delta_nats_per_target"] == 0
    assert result["upper_one_sided_95pct"] == pytest.approx(.01)
    assert result["policy"]["bootstrap_samples"] == 10000


def test_bootstrap_rejects_mismatched_pair_and_nonfinite():
    native = dict(a=dict(nll_sum=2, target_tokens=1))
    with pytest.raises(ValueError, match="identities"):
        pair.paired_bootstrap(native, {})
    with pytest.raises(ValueError, match="target"):
        pair.paired_bootstrap(native, dict(a=dict(nll_sum=2, target_tokens=2)))
    with pytest.raises(ValueError, match="Finite"):
        pair.paired_bootstrap(native, dict(a=dict(nll_sum=float("nan"), target_tokens=1)))


@pytest.mark.parametrize("delta,passed", [(0.005, True), (0.011, False), (-0.2, True)])
def test_constant_delta_noninferiority(delta, passed):
    a = {str(i): dict(nll_sum=2*(i+1), target_tokens=i+1) for i in range(23)}
    b = {str(i): dict(nll_sum=(2+delta)*(i+1), target_tokens=i+1) for i in range(23)}
    result = pair.paired_bootstrap(a, b)
    assert result["delta_nats_per_target"] == pytest.approx(delta)
    assert result["upper_one_sided_95pct"] == pytest.approx(delta)
    assert result["passed"] is passed


def test_record_reaggregation_padding_and_disjointness():
    fixture, quality, training = quality_fixture()
    assert pair.aggregate_quality(quality, fixture, training) == quality["score"]
    changed = copy.deepcopy(quality)
    changed["per_rank"][5]["records"][-1]["nll_sum"] = 1
    with pytest.raises(ValueError, match="record"):
        pair.aggregate_quality(changed, fixture, training)
    changed = copy.deepcopy(quality)
    changed["score"]["per_repo"]["repo0"]["nll_sum"] += 1
    with pytest.raises(ValueError, match="aggregation"):
        pair.aggregate_quality(changed, fixture, training)
    training["examples"][0]["source"]["repo"] = "repo0"
    with pytest.raises(ValueError, match="overlap"):
        pair.aggregate_quality(quality, fixture, training)


def make_closed_job(tmp_path):
    job = tmp_path / "job"
    worker = job / "worker"
    sources = job / "sources"
    worker.mkdir(parents=True)
    sources.mkdir()
    pins = {}
    def pin(name, value):
        raw = value if isinstance(value, bytes) else json.dumps(value).encode()
        digest = hashlib.sha256(raw).hexdigest()
        (sources / digest).write_bytes(raw)
        pins[name] = digest
        return digest
    def write(path, value):
        path.write_text(json.dumps(value))
    own_path = str(Path(pair.__file__).resolve())
    pin(own_path, Path(own_path).read_bytes())
    declared = dict(declared_before_training=True, updates=3, quality_pair_policy=pair.POLICY,
        training_screen=dict(global_loss_absolute_difference_max=.02,
            preclip_gradient_norm_relative_difference_max=.05, require_finite=True,
            require_nonzero_lora_A_after_update1=True))
    pin("/source/training_qualification_plan.json", declared)
    fixture, quality, training = quality_fixture()
    fixture_sha = pin("/source/heldout.json", fixture)
    training_sha = pin("/source/training.json", training)
    plan = dict(job_label="pilot", queue_directory=str(job), artifact_directory=str(worker),
        plan_path="/source/native-plan.json", GPU_UUIDs=[f"GPU-{rank}" for rank in range(6)],
        mode="pilot", attention="native", updates=3, minimum_seconds=0, capture_local_gradients=True,
        operation=dict(actual_tokens=[32140, 32101, 32212, 32142, 32078, 32157], global_target_tokens=2027,
                       learning_rate=1e-5, gradient_clip=1.0),
        quality_fixture=dict(path="/source/heldout.json", sha256=fixture_sha), inputs="/source/training.json",
        checkpoint_identity=dict(path="checkpoint", stat=[1, 2, 3, 4], header_sha256="header"),
        source_sha256=pins.copy())
    plan_sha = pin(plan["plan_path"], plan)
    manifest = dict(gpus=list(range(6)), label="pilot", source_sha256=pins)
    write(job / "job.json", manifest)
    write(job / "launch.json", dict(gpus=list(range(6)), uuids=plan["GPU_UUIDs"],
        job_sha256=pair.sha(job / "job.json"), source_sha256=pins))
    write(job / "receipt.json", dict(exit_code=0, finished_utc="2026-10-13T00:00:00Z"))
    write(worker / "launch.json", dict(plan_sha256=plan_sha))
    write(worker / "summary.json", dict(passed=True, plan_sha256=plan_sha, mode="pilot", attention="native", updates=3))
    quality.update(inputs_sha256=fixture_sha, training_inputs_sha256=training_sha,
                   attention="gemma_tiled_efficient_training_v8")
    write(worker / "quality.json", quality)
    names = [f"layer{i}.lora_A" for i in range(220)]
    for rank in range(6):
        target = 342 if rank == 5 else 337
        rows = [dict(warmup=update == 0, optimizer_step=max(1, update), raw_gathers=120,
            input_tokens=plan["operation"]["actual_tokens"][rank], target_tokens=target,
            completion=dict(stable_trainable_tensors=220, full60=True),
            gradient_sync=dict(parameters=220, world_size=6, gradient_divisor=6, loss_world_size_scale=6),
            global_loss_contribution=1/3, adapter_grad_norm=2.0,
            nonzero_lora_a_gradient_count=0 if update < 2 else 110) for update in range(4)]
        native = dict(rank=rank, rows=rows, optimizer_steps=3, all220_LoRA_gradients=True,
            cleanup_complete=True, raw_gathers=480, arithmetic=dict(supervised_tokens=target),
            original_adapter_sha256="initial", postupdate_adapter_sha256="final")
        write(worker / f"rank{rank}.result.json", native)
        write(worker / f"rank{rank}.json", dict(rank=rank, rows=rows))
        tensors = {}
        for i, name in enumerate(names):
            tensors[f"parameter_{i}"] = dict(parameter_name=name, global_shape=[32, 128])
            for key in ("step", "exp_avg", "exp_avg_sq"):
                tensors[f"optimizer_{i}_{key}"] = dict(optimizer_key=key)
        write(worker / f"rank{rank}.training-state.json", dict(format="sft_local_adapter_adam_state_v1",
            rank=rank, world_size=6, parameter_names=names, tensors=tensors))
        (worker / f"rank{rank}.training-state.safetensors").write_bytes(b"test payload retained")
        for update in range(1, 4):
            write(worker / f"rank{rank}.update{update}.local_gradients.json", dict(rank=rank, update=update,
                parameters=[dict(name=name, mean=.1, rms=.2, maximum_absolute=.3, nonzero_fraction=.5) for name in names]))
    return job


def test_closed_job_load_and_matched_training_screen(tmp_path):
    job = make_closed_job(tmp_path)
    native = pair.load_job(job, "native")
    fused = copy.deepcopy(native)
    fused["plan"]["attention"] = "fused"
    result = pair.compare(native, fused)
    assert result["short_endpoint_passed"]
    assert not result["training_quality_qualified"]
    assert result["query600"] == dict(native=[], fused=[])
    for rank in fused["ranks"]:
        rank["rows"][2]["adapter_grad_norm"] = 2.2
    result = pair.compare(native, fused)
    assert not result["short_endpoint_passed"]
    assert not result["training_screen"]["steps"][1]["passed"]


def test_closed_job_rejects_unfinished_and_mutated_sources(tmp_path):
    job = make_closed_job(tmp_path)
    receipt = job / "receipt.json"
    original = receipt.read_bytes()
    receipt.write_text(json.dumps(dict(exit_code=None, finished_utc=None)))
    with pytest.raises(ValueError, match="closed"):
        pair.load_job(job, "native")
    receipt.write_bytes(original)
    manifest = json.loads((job / "job.json").read_text())
    (job / "sources" / next(iter(manifest["source_sha256"].values()))).write_bytes(b"mutated")
    with pytest.raises(ValueError, match="digest"):
        pair.load_job(job, "native")


@pytest.mark.parametrize("change,match", [
    (lambda r: r["plan"]["checkpoint_identity"].update(header_sha256="different"), "checkpoint"),
    (lambda r: r["plan"].update(updates=4), "updates"),
    (lambda r: r["source_sha256"].update({"/extra.py": "extra"}), "Python"),
    (lambda r: r["ranks"][0].update(original_adapter_sha256="other"), "initial"),
])
def test_matched_pair_rejects_identity_drift(tmp_path, change, match):
    native = pair.load_job(make_closed_job(tmp_path), "native")
    fused = copy.deepcopy(native)
    fused["plan"]["attention"] = "fused"
    change(fused)
    with pytest.raises(ValueError, match=match):
        pair.compare(native, fused)
