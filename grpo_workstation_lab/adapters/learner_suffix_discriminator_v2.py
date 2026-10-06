"""Four-forward, six-rank learner-only suffix discriminator. No optimizer."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time

from qat_train import BASE, ROOT, init_qat_fsdp2_policy
import replay_v3_first as replay
from apv3_outlier_trace_v4 import mask_row

LAB = ROOT / "grpo_workstation_lab"
OUT = LAB / "experiments/LEARNERSUFFIXV2"
MANIFEST = OUT / "manifest.json"
PREFIX_LENGTH = 1394
FULL_LENGTH = 1485
SHARED_COUNT = 92
FUTURE_ID = 100
REPEAT_MAX_NATS = 2e-5
FUTURE_MULTIPLE = 5
SOURCE_NAMES = (
    "grpo_workstation_lab/adapters/learner_suffix_discriminator_v2.py",
    "grpo_workstation_lab/tests/test_learner_suffix_discriminator_v2.py",
    "grpo_workstation_lab/adapters/replay_v3_first.py",
    "grpo_workstation_lab/adapters/apv3_outlier_trace_v4.py",
    "grpo_workstation_lab/adapters/qat_train.py",
    "grpo_workstation_lab/adapters/qat_full_update.py",
    "grpo_workstation_lab/adapters/qat_load_probe.py",
    "benchmarks/resum_training.py",
    "benchmarks/.venv/lib/python3.12/site-packages/transformers/models/gemma4/modeling_gemma4.py",
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path: Path) -> str:
    return replay.file_sha(path)


def ids_sha(ids: list[int]) -> str:
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def atomic_new_json(path: Path, row: dict) -> None:
    require(not path.exists(), f"output already exists: {path.name}")
    raw = (json.dumps(row, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temp = Path(temp_name)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temp, path)  # create-only; never replace an existing receipt
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        temp.unlink(missing_ok=True)


def self_start_ticks() -> int:
    return int(Path(f"/proc/{os.getpid()}/stat").read_text().rsplit(")", 1)[1].split()[19])


def phase_scores_receipt(output_dir: Path, rank: int, label: str,
                         manifest_sha: str, gpu_uuid: str, variant_sha: str,
                         scores: list[float]) -> str:
    require(label in {"A", "B", "B_repeat", "C"}, "unknown score phase")
    require(len(scores) == SHARED_COUNT and all(type(value) in (int, float) and
            math.isfinite(value) for value in scores), "92 finite scores required")
    require(len(variant_sha) == 64 and bool(os.environ.get("INVOCATION_ID")),
            "score identity missing")
    path = output_dir / f"phase_scores_rank_{rank}_{label}.json"
    require(not (output_dir / f"phase_rank_{rank}_after_{label}.json").exists(),
            "phase marker precedes score receipt")
    score_sha = ids_sha(scores)
    atomic_new_json(path, {"schema_version": 1, "experiment_id": "LEARNERSUFFIXV2",
        "rank": rank, "label": label, "pid": os.getpid(),
        "start_ticks": self_start_ticks(), "invocation_id": os.environ["INVOCATION_ID"],
        "manifest_sha256": manifest_sha, "gpu_uuid": gpu_uuid,
        "variant_id_sha256": variant_sha, "score_array_sha256": score_sha,
        "scores": scores, "monotonic_ns": time.monotonic_ns()})
    return score_sha


def phase_receipt(output_dir: Path, rank: int, phase: str, manifest_sha: str,
                  gpu_uuid: str, *, variant_sha: str | None = None,
                  score_sha: str | None = None) -> None:
    require(phase in {"after_load", "after_A", "after_B", "after_B_repeat", "after_C"},
            "unknown forward phase")
    require((variant_sha is None and score_sha is None) if phase == "after_load" else
            (isinstance(variant_sha, str) and isinstance(score_sha, str) and
             len(variant_sha) == len(score_sha) == 64), "phase payload differs")
    require(bool(os.environ.get("INVOCATION_ID")), "phase invocation missing")
    if phase != "after_load":
        label = phase.removeprefix("after_")
        path = output_dir / f"phase_scores_rank_{rank}_{label}.json"
        require(path.exists(), "durable phase scores missing")
        score_row = json.loads(path.read_text())
        require(score_row.get("experiment_id") == "LEARNERSUFFIXV2" and
                score_row.get("rank") == rank and score_row.get("label") == label and
                score_row.get("pid") == os.getpid() and
                score_row.get("start_ticks") == self_start_ticks() and
                score_row.get("invocation_id") == os.environ["INVOCATION_ID"] and
                score_row.get("manifest_sha256") == manifest_sha and
                score_row.get("gpu_uuid") == gpu_uuid and
                score_row.get("variant_id_sha256") == variant_sha and
                score_row.get("score_array_sha256") == score_sha and
                len(score_row.get("scores", [])) == SHARED_COUNT and
                ids_sha(score_row["scores"]) == score_sha and
                all(type(value) in (int, float) and math.isfinite(value)
                    for value in score_row["scores"]),
                "phase score receipt linkage differs")
    atomic_new_json(output_dir / f"phase_rank_{rank}_{phase}.json", {
        "schema_version": 1, "experiment_id": "LEARNERSUFFIXV2",
        "rank": rank, "phase": phase, "pid": os.getpid(),
        "start_ticks": self_start_ticks(),
        "invocation_id": os.environ.get("INVOCATION_ID"),
        "manifest_sha256": manifest_sha, "gpu_uuid": gpu_uuid,
        "monotonic_ns": time.monotonic_ns(),
        "variant_id_sha256": variant_sha, "score_array_sha256": score_sha})


def validate_manifest() -> dict:
    row = json.loads(MANIFEST.read_text())
    require(row.get("id") == "LEARNERSUFFIXV2" and
            row.get("source_sha256") is not None and
            set(row["source_sha256"]) == set(SOURCE_NAMES), "manifest/source set differs")
    for name, expected in row["source_sha256"].items():
        require(sha(ROOT / name) == expected, f"source changed: {name}")
    require(row.get("input_manifest_sha256") == replay.INPUT_SHA and
            row.get("action_capture_sha256") == replay.ACTION_SHA and
            row.get("v3_contract_sha256") == replay.CONTRACT_SHA and
            row.get("base_sha256") == replay.BASE_SHA and
            row.get("prefix_length") == PREFIX_LENGTH and
            row.get("full_length") == FULL_LENGTH and
            row.get("shared_action_count") == SHARED_COUNT and
            row.get("future_replacement_token_id") == FUTURE_ID and
            row.get("repeat_max_nats") == REPEAT_MAX_NATS and
            row.get("future_effect_multiple_of_repeat") == FUTURE_MULTIPLE and
            row.get("resource_request", {}).get("timeout_seconds") == 1800 and
            row.get("optimizer_steps_max") == 0, "experiment contract differs")
    return row


def plan(case: dict) -> dict[str, list[int]]:
    full = case["prompt"] + case["generated"]
    require(len(full) == FULL_LENGTH and len(case["prompt"]) == replay.PROMPT_COUNT and
            len(case["generated"]) == replay.ACTION_COUNT and
            full[PREFIX_LENGTH - 1] == case["generated"][SHARED_COUNT - 1],
            "frozen midpoint IDs differ")
    changed = full[:PREFIX_LENGTH] + [FUTURE_ID] * (FULL_LENGTH - PREFIX_LENGTH)
    require(full[:PREFIX_LENGTH] == changed[:PREFIX_LENGTH] and
            len(changed) == FULL_LENGTH and changed != full,
            "future-only replacement differs")
    return {"A": full[:PREFIX_LENGTH], "B": full, "B_repeat": full.copy(), "C": changed}


def compare(scores: dict[str, list[float]]) -> dict:
    require(set(scores) == {"A", "B", "B_repeat", "C"} and
            all(len(v) == SHARED_COUNT and all(math.isfinite(x) for x in v)
                for v in scores.values()), "four finite 92-score rows required")
    delta = {"A_minus_B": [a - b for a, b in zip(scores["A"], scores["B"])],
             "B_minus_B_repeat": [a - b for a, b in zip(scores["B"], scores["B_repeat"])],
             "B_minus_C": [a - b for a, b in zip(scores["B"], scores["C"])]}
    maxima = {name: max(map(abs, values)) for name, values in delta.items()}
    means = {name: sum(map(abs, values)) / SHARED_COUNT for name, values in delta.items()}
    worst = max(range(SHARED_COUNT), key=lambda j: abs(delta["A_minus_B"][j]))
    repeat_ok = maxima["B_minus_B_repeat"] <= REPEAT_MAX_NATS
    reproduced = (means["A_minus_B"] <= replay.MEAN_LIMIT and
                  maxima["A_minus_B"] > replay.MAX_LIMIT)
    effect_gate = max(REPEAT_MAX_NATS, FUTURE_MULTIPLE * maxima["B_minus_B_repeat"])
    branch = ("repeat_unstable" if not repeat_ok else
              "original_suffix_not_reproduced" if not reproduced else
              "future_values_affect_shared_scores" if maxima["B_minus_C"] > effect_gate else
              "length_or_dispatch_candidate")
    return {"branch": branch, "signed_deltas": delta, "mean_abs_nats": means,
            "max_abs_nats": maxima, "worst_original_action_index": worst,
            "worst_absolute_target_position": replay.PROMPT_COUNT + worst,
            "repeat_stable": repeat_ok, "original_suffix_failure_reproduced": reproduced,
            "future_effect_gate_nats": effect_gate,
            "v3_mean_limit_unchanged": replay.MEAN_LIMIT,
            "v3_max_limit_unchanged": replay.MAX_LIMIT}


@contextmanager
def mask_capture(policy, torch, length: int):
    """Capture each original shared query from actual layer arguments."""
    masks = {}
    handles = []
    for layer, kind in ((0, "sliding_attention"), (5, "full_attention")):
        require(policy.config.layer_types[layer] == kind, "representative layer type differs")
        def hook(module, _args, kwargs, *, kind=kind):
            require(kind not in masks, "attention hook invoked twice")
            causal = getattr(module, "is_causal", None)
            require(type(causal) is bool, "actual is_causal unavailable")
            actual = kwargs.get("attention_mask")
            masks[kind] = [mask_row(actual, replay.PROMPT_COUNT + j - 1,
                                    length, kind, torch, is_causal=causal)
                           for j in range(SHARED_COUNT)]
        handles.append(policy.text_model.layers[layer].self_attn.register_forward_pre_hook(
            hook, with_kwargs=True))
    try:
        yield masks
        require(set(masks) == {"sliding_attention", "full_attention"},
                "representative attention hooks missing")
    finally:
        for handle in handles:
            handle.remove()


def run() -> None:
    require(os.environ.get("QAT_LAB_GPU_LEASE") == "1" and
            os.environ.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID" and
            os.environ.get("CUDA_VISIBLE_DEVICES") == "0,1,2,3,4,5" and
            bool(os.environ.get("INVOCATION_ID")), "reviewed exact six-GPU lease required")
    import torch
    import torch.distributed as dist
    sys.path.insert(0, str(ROOT / "benchmarks"))
    import resum_training as resum
    from qat_full_update import verify_rank_device_identity
    from qat_load_probe import model_counts

    rank = int(os.environ["LOCAL_RANK"])
    require(rank in range(6), "six ranks required")
    identity = verify_rank_device_identity(rank)
    require(identity.get("gpu_uuid") == replay.UUIDS[rank], "rank GPU UUID differs")
    torch.cuda.set_device(rank)
    total = torch.cuda.get_device_properties(rank).total_memory / 2**30
    require(replay.PEAK_ESTIMATE_GIB[rank] + 2 <= total,
            "estimated peak plus physical reserve infeasible")
    torch.cuda.set_per_process_memory_fraction(replay.ALLOCATOR_CAP_GIB[rank] / total, rank)
    dist.init_process_group("nccl")
    try:
        require(dist.get_world_size() == 6, "exactly six ranks required")
        payload = [None]
        if rank == 0:
            try:
                require(all(not (OUT / f"rank_{i}.json").exists() for i in range(6)) and
                        not (OUT / "result.json").exists(), "output already has receipts")
                validate_manifest()
                case = replay.validate_capture()
                require(sha(BASE / "model.safetensors") == replay.BASE_SHA,
                        "packed QAT base changed")
                for name, expected in json.loads(replay.INPUT.read_text())["source_sha256"].items():
                    require(sha(ROOT / name) == expected, f"QAT source changed: {name}")
                variants = plan(case)
                manifest = json.loads(MANIFEST.read_text())
                require({name: ids_sha(ids) for name, ids in variants.items()} ==
                        manifest["variant_id_sha256"], "variant ID digest differs")
                payload[0] = {"case": case, "variants": variants}
            except Exception as error:
                payload[0] = {"error": f"{type(error).__name__}: {error}"}
        dist.broadcast_object_list(payload, src=0)
        require("error" not in payload[0], str(payload[0].get("error")))
        case, variants = payload[0]["case"], payload[0]["variants"]
        replay.memory_gate(dist, torch, rank, "before_load", 22.0)
        policy = resum.make_policy(BASE, rank=32, alpha=64, attention_backend="sdpa")
        require(policy.config.final_logit_softcapping == 30 and
                FUTURE_ID < policy.config.vocab_size, "model config differs")
        policy, _ = init_qat_fsdp2_policy(policy, BASE)
        policy.eval()
        counts = model_counts(policy)
        require(counts["lora_parameters"] == 43827200 and
                counts["frozen_base_parameters"] == 30697345280 and
                counts["lora_tensor_count"] == 220 and
                policy.lm_head.weight is policy.text_model.embed_tokens.weight,
                "rank32 frozen QAT model differs")
        b_params = [p for name, p in policy.named_parameters() if name.endswith("lora_B.weight")]
        require(len(b_params) == 110 and all(torch.count_nonzero(
                p.to_local() if hasattr(p, "to_local") else p).item() == 0 for p in b_params),
                "zero LoRA state differs")
        phase_receipt(OUT, rank, "after_load", sha(MANIFEST), identity["gpu_uuid"])
        positions = torch.arange(replay.PROMPT_COUNT, PREFIX_LENGTH, dtype=torch.long,
                                 device="cuda")
        scores, masks = {}, {}
        with torch.no_grad():
            for label in ("A", "B", "B_repeat", "C"):
                replay.memory_gate(dist, torch, rank, f"before_{label}", 4.0)
                ids = torch.tensor(variants[label], dtype=torch.long, device="cuda")
                with mask_capture(policy, torch, len(variants[label])) as observed:
                    scores[label] = replay.score(policy, ids, positions, resum)
                masks[label] = observed
                score_sha = phase_scores_receipt(
                    OUT, rank, label, sha(MANIFEST), identity["gpu_uuid"],
                    ids_sha(variants[label]), scores[label])
                phase_receipt(OUT, rank, f"after_{label}", sha(MANIFEST),
                              identity["gpu_uuid"], variant_sha=ids_sha(variants[label]),
                              score_sha=score_sha)
                torch.cuda.empty_cache()
        comparison = compare(scores)
        peak = torch.cuda.max_memory_reserved(rank) / 2**30
        require(peak <= replay.PEAK_ESTIMATE_GIB[rank], "allocator peak exceeds estimate")
        report = {"schema_version": 1, "id": "LEARNERSUFFIXV2", "rank": rank,
                  "rank_identity": identity, "manifest_sha256": sha(MANIFEST),
                  "base_sha256": replay.BASE_SHA,
                  "input_manifest_sha256": replay.INPUT_SHA,
                  "action_capture_sha256": replay.ACTION_SHA,
                  "v3_contract_sha256": replay.CONTRACT_SHA,
                  "variant_ids": variants,
                  "variant_id_sha256": {k: ids_sha(v) for k, v in variants.items()},
                  "shared_original_action_indices": list(range(SHARED_COUNT)),
                  "shared_target_token_ids": case["generated"][:SHARED_COUNT],
                  "scores": scores,
                  "score_array_sha256": {k: ids_sha(v) for k, v in scores.items()},
                  "mask_rows": masks, "comparison": comparison,
                  "attention_backend": "math_sdpa", "optimizer_step": False,
                  "qualified_for_optimizer": False,
                  "full_per_action_prefix_invariance_verified": False,
                  "peak_cuda_reserved_gib": peak}
        path = OUT / f"rank_{rank}.json"
        atomic_new_json(path, report)
        gathered = [None] * 6
        dist.all_gather_object(gathered, {"rank": rank, "report_sha256": sha(path),
                                         "branch": comparison["branch"]})
        if rank == 0:
            require(sorted(x["rank"] for x in gathered) == list(range(6)),
                    "rank receipts missing")
            atomic_new_json(OUT / "result.json", {"schema_version": 1,
                "id": "LEARNERSUFFIXV2", "manifest_sha256": sha(MANIFEST),
                "ranks": gathered, "optimizer_step": False,
                "qualified_for_optimizer": False,
                "v3_parity_gate": "still_failed_unchanged"})
        print(json.dumps({"event": "rank_complete", "rank": rank,
                          "branch": comparison["branch"], "peak_gib": peak}), flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    if sys.argv[1:]:
        raise SystemExit("No arguments accepted")
    run()
