"""No-update BF16 matmul reduction probe on frozen V2 task #5 A/B IDs."""
from __future__ import annotations

from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import sys
import time

from qat_train import BASE, ROOT, init_qat_fsdp2_policy
import replay_v3_first as replay
import learner_suffix_discriminator_v2 as v2

EXPERIMENT_ID = "LEARNERBF16SHAPEV1"
OUT = ROOT / "grpo_workstation_lab/experiments" / EXPERIMENT_ID
MANIFEST = OUT / "manifest.json"
CONFIG = ROOT / "grpo_workstation_lab/configs/learner_bf16_shape_v1.json"
CONFIG_SHA = "70d67d06ed7a8cb41d5ec65e9cd5f6e7e37c90e626ffcb28647ca603e7f6f4e7"
BASELINE = ROOT / "grpo_workstation_lab/experiments/LEARNERSUFFIXV2"
BASELINE_RESULT_SHA = "5129076d79da6b29d7c9e743ea79a624cfb0bb7ff4e173b31d3acf870b8f0b37"
BASELINE_MAX_NATS = 2e-5
MODES = (("true", True), ("false", False))
LABELS = ("true_A", "true_B", "false_A", "false_B", "false_B_repeat")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def finite92(values):
    return (isinstance(values, list) and len(values) == v2.SHARED_COUNT and
            all(type(x) in (float, int) and math.isfinite(x) for x in values))


def validate_manifest():
    require(v2.sha(CONFIG) == CONFIG_SHA, "prospective BF16 contract changed")
    row = json.loads(MANIFEST.read_text())
    required_sources = {
        "grpo_workstation_lab/adapters/learner_bf16_shape_v1.py",
        "grpo_workstation_lab/adapters/learner_suffix_discriminator_v2.py",
        "grpo_workstation_lab/adapters/replay_v3_first.py",
        "grpo_workstation_lab/adapters/apv3_outlier_trace_v4.py",
        "grpo_workstation_lab/adapters/qat_train.py",
        "grpo_workstation_lab/adapters/qat_full_update.py",
        "grpo_workstation_lab/adapters/qat_load_probe.py",
        "benchmarks/resum_training.py",
        "benchmarks/.venv/lib/python3.12/site-packages/transformers/models/gemma4/modeling_gemma4.py",
    }
    require(row.get("id") == EXPERIMENT_ID and row.get("optimizer_steps_max") == 0 and
            required_sources <= set(row.get("source_sha256", {})) and
            row.get("contract_sha256") == CONFIG_SHA and
            row.get("baseline_result_sha256") == v2.sha(BASELINE / "result.json") and
            row.get("baseline_result_sha256") == BASELINE_RESULT_SHA and
            row.get("baseline_max_nats") == BASELINE_MAX_NATS and
            row.get("base_sha256") == replay.BASE_SHA and
            row.get("input_manifest_sha256") == replay.INPUT_SHA and
            row.get("action_capture_sha256") == replay.ACTION_SHA and
            row.get("v3_contract_sha256") == replay.CONTRACT_SHA and
            row.get("variant_id_sha256") ==
            {k: v2.ids_sha(v) for k, v in v2.plan(replay.validate_capture()).items()
             if k in ("A", "B")} and
            row.get("source_sha256", {}).get(
                "grpo_workstation_lab/adapters/learner_bf16_shape_v1.py") ==
            v2.sha(Path(__file__)), "BF16 manifest identity differs")
    for name, expected in row["source_sha256"].items():
        require(v2.sha(ROOT / name) == expected, f"source changed: {name}")
    return row


def baseline_scores(rank):
    result = json.loads((BASELINE / "result.json").read_text())
    require(result.get("id") == "LEARNERSUFFIXV2" and
            result.get("manifest_sha256") ==
            v2.sha(BASELINE / "manifest.json") and
            len(result.get("ranks", [])) == 6, "V2 result identity differs")
    item = next((x for x in result["ranks"] if x.get("rank") == rank), None)
    path = BASELINE / f"rank_{rank}.json"
    require(item is not None and item.get("report_sha256") == v2.sha(path),
            "V2 rank report differs")
    report = json.loads(path.read_text())
    require(report.get("rank_identity", {}).get("gpu_uuid") == replay.UUIDS[rank] and
            report.get("base_sha256") == replay.BASE_SHA and
            report.get("optimizer_step") is False, "V2 rank provenance differs")
    scores = {}
    for label in ("A", "B"):
        receipt = json.loads((BASELINE / f"phase_scores_rank_{rank}_{label}.json").read_text())
        values = receipt.get("scores")
        require(receipt.get("experiment_id") == "LEARNERSUFFIXV2" and
                receipt.get("rank") == rank and receipt.get("label") == label and
                receipt.get("gpu_uuid") == replay.UUIDS[rank] and
                receipt.get("manifest_sha256") == result["manifest_sha256"] and
                receipt.get("score_array_sha256") == v2.ids_sha(values) and
                report.get("score_array_sha256", {}).get(label) == v2.ids_sha(values) and
                finite92(values), "V2 baseline receipt differs")
        scores[label] = values
    return scores


@contextmanager
def reduction_mode(matmul_backend, value):
    previous = matmul_backend.allow_bf16_reduced_precision_reduction
    try:
        matmul_backend.allow_bf16_reduced_precision_reduction = value
        require(matmul_backend.allow_bf16_reduced_precision_reduction is value,
                "BF16 reduction flag did not take effect")
        yield
    finally:
        matmul_backend.allow_bf16_reduced_precision_reduction = previous
        require(matmul_backend.allow_bf16_reduced_precision_reduction is previous,
                "BF16 reduction flag was not restored")


def phase_receipts(rank, label, scores, manifest_sha, gpu_uuid, variant_sha,
                   flag_readback):
    require(label in LABELS and finite92(scores) and type(flag_readback) is bool,
            "invalid BF16 score phase")
    require(flag_readback is label.startswith("true_"), "BF16 flag readback differs")
    score_sha = v2.ids_sha(scores)
    common = {"schema_version": 1, "experiment_id": EXPERIMENT_ID,
              "rank": rank, "label": label, "pid": os.getpid(),
              "start_ticks": v2.self_start_ticks(),
              "invocation_id": os.environ["INVOCATION_ID"],
              "manifest_sha256": manifest_sha, "gpu_uuid": gpu_uuid,
              "variant_id_sha256": variant_sha,
              "score_array_sha256": score_sha,
              "bf16_reduced_precision_reduction_readback": flag_readback,
              "monotonic_ns": time.monotonic_ns()}
    score_path = OUT / f"phase_scores_rank_{rank}_{label}.json"
    marker_path = OUT / f"phase_rank_{rank}_after_{label}.json"
    require(not marker_path.exists(), "phase marker precedes score receipt")
    v2.atomic_new_json(score_path, {**common, "scores": scores})
    saved = json.loads(score_path.read_text())
    require(saved == {**common, "scores": scores}, "durable BF16 score differs")
    v2.atomic_new_json(marker_path, {**common, "phase": f"after_{label}",
                                    "monotonic_ns": time.monotonic_ns()})


def compare(rank_scores, baseline):
    require(set(rank_scores) == set(LABELS) and
            all(finite92(v) for v in rank_scores.values()) and
            set(baseline) == {"A", "B"} and
            all(finite92(v) for v in baseline.values()), "four score arrays required")
    baseline_max = max(abs(a - b) for label in ("A", "B") for a, b in
                       zip(rank_scores[f"true_{label}"], baseline[label]))
    within = {mode: [a - b for a, b in
                      zip(rank_scores[f"{mode}_A"], rank_scores[f"{mode}_B"])]
              for mode, _ in MODES}
    switch = {label: [a - b for a, b in
                      zip(rank_scores[f"true_{label}"], rank_scores[f"false_{label}"])]
              for label in ("A", "B")}
    repeat = [a - b for a, b in zip(rank_scores["false_B"],
                                  rank_scores["false_B_repeat"])]
    repeat_max = max(map(abs, repeat))
    maxima = {mode: max(map(abs, delta)) for mode, delta in within.items()}
    means = {mode: sum(map(abs, delta)) / v2.SHARED_COUNT
             for mode, delta in within.items()}
    shape_change_max = max(abs(a - b) for a, b in
                           zip(within["true"], within["false"]))
    return {"baseline_true_max_abs_nats": baseline_max,
            "baseline_true_reproduced": baseline_max <= BASELINE_MAX_NATS,
            "within_mode_A_minus_B": within,
            "within_mode_max_abs_nats": maxima,
            "within_mode_mean_abs_nats": means,
            "max_true_minus_false_shape_delta_nats": shape_change_max,
            "original_v3_limits_unchanged": {"mean_abs_nats": replay.MEAN_LIMIT,
                                             "max_abs_nats": replay.MAX_LIMIT},
            "true_minus_false": switch,
            "true_minus_false_max_abs_nats":
                {label: max(map(abs, delta)) for label, delta in switch.items()},
            "false_B_minus_B_repeat": repeat,
            "false_repeat_max_abs_nats": repeat_max,
            "interpretation": ("baseline_not_reproduced" if baseline_max > BASELINE_MAX_NATS
                               else "false_repeat_unstable" if repeat_max > BASELINE_MAX_NATS
                               else "reduction_flag_changes_shape_difference"
                               if shape_change_max > BASELINE_MAX_NATS
                               else "reduction_flag_not_decisive"),
            "v3_parity_gate": "still_failed_unchanged"}


def mask_relations(mask_hashes, archived_masks):
    require(set(mask_hashes) == set(LABELS) and
            set(archived_masks) >= {"A", "B"}, "five mask digests required")
    baseline_match = all(mask_hashes[f"true_{label}"] ==
                         v2.ids_sha(archived_masks[label]) for label in ("A", "B"))
    false_match = (mask_hashes["false_A"] == mask_hashes["true_A"] and
                   mask_hashes["false_B"] == mask_hashes["true_B"] and
                   mask_hashes["false_B_repeat"] == mask_hashes["false_B"])
    return {"true_matches_v2": baseline_match, "false_matches_true_and_repeat": false_match}


def interpretation_permission(gathered):
    require(sorted(item["rank"] for item in gathered) == list(range(6)),
            "six rank decisions required")
    baseline = all(item["baseline_reproduced"] is True for item in gathered)
    repeat = all(item["false_repeat_stable"] is True for item in gathered)
    masks = all(item["false_masks_match"] is True for item in gathered)
    return {"all_rank_true_baseline_reproduced": baseline,
            "all_rank_false_repeat_stable": repeat,
            "all_rank_false_masks_match": masks,
            "cross_rank_interpretation_allowed": baseline and repeat and masks}


def cross_architecture(gathered):
    require(sorted(item["rank"] for item in gathered) == list(range(6)) and
            all(set(item["within_mode_A_minus_B"]) == {"true", "false"} and
                all(finite92(v) for v in item["within_mode_A_minus_B"].values()) and
                set(item["scores"]) == set(LABELS) and
                all(finite92(v) for v in item["scores"].values())
                for item in gathered), "six rank delta arrays required")
    by_rank = {item["rank"]: item["within_mode_A_minus_B"] for item in gathered}
    raw_by_rank = {item["rank"]: item["scores"] for item in gathered}
    groups = {"5090": (0, 1, 5), "4090": (2, 3, 4)}
    output = {}
    for mode, _ in MODES:
        means = {arch: [sum(by_rank[r][mode][i] for r in ranks) / len(ranks)
                        for i in range(v2.SHARED_COUNT)]
                 for arch, ranks in groups.items()}
        output[mode] = {
            "mean_delta_by_architecture": means,
            "max_5090_minus_4090_abs_nats": max(abs(a - b) for a, b in
                                                 zip(means["5090"], means["4090"])),
            "max_within_architecture_spread_nats": {
                arch: max(abs(by_rank[a][mode][i] - by_rank[b][mode][i])
                          for a in ranks for b in ranks for i in range(v2.SHARED_COUNT))
                for arch, ranks in groups.items()},
            "same_input_scores": {}}
        for label in ("A", "B"):
            key = f"{mode}_{label}"
            raw_means = {arch: [sum(raw_by_rank[r][key][i] for r in ranks) / len(ranks)
                                for i in range(v2.SHARED_COUNT)]
                         for arch, ranks in groups.items()}
            output[mode]["same_input_scores"][label] = {
                "mean_by_architecture": raw_means,
                "max_5090_minus_4090_abs_nats": max(abs(a - b) for a, b in
                                                     zip(raw_means["5090"],
                                                         raw_means["4090"]))}
    return output


def run():
    require(os.environ.get("QAT_LAB_GPU_LEASE") == "1" and
            os.environ.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID" and
            os.environ.get("CUDA_VISIBLE_DEVICES") == "0,1,2,3,4,5" and
            bool(os.environ.get("INVOCATION_ID")), "reviewed six-GPU lease required")
    import torch
    import torch.distributed as dist
    from qat_full_update import verify_rank_device_identity
    from qat_load_probe import model_counts
    sys.path.insert(0, str(ROOT / "benchmarks"))
    import resum_training as resum

    rank = int(os.environ["LOCAL_RANK"])
    require(rank in range(6), "six ranks required")
    identity = verify_rank_device_identity(rank)
    require(identity.get("gpu_uuid") == replay.UUIDS[rank], "rank GPU UUID differs")
    torch.cuda.set_device(rank)
    total = torch.cuda.get_device_properties(rank).total_memory / 2**30
    require(replay.PEAK_ESTIMATE_GIB[rank] + 2 <= total, "physical reserve infeasible")
    torch.cuda.set_per_process_memory_fraction(replay.ALLOCATOR_CAP_GIB[rank] / total, rank)
    dist.init_process_group("nccl")
    try:
        require(dist.get_world_size() == 6, "six ranks required")
        payload = [None]
        if rank == 0:
            try:
                manifest = validate_manifest()
                case = replay.validate_capture()
                variants = {k: v for k, v in v2.plan(case).items() if k in ("A", "B")}
                require(v2.sha(BASE / "model.safetensors") == replay.BASE_SHA,
                        "packed QAT base changed")
                for name, expected in json.loads(replay.INPUT.read_text())["source_sha256"].items():
                    require(v2.sha(ROOT / name) == expected, f"QAT source changed: {name}")
                require(not any(OUT.glob("phase_*")) and not any(OUT.glob("rank_*.json")) and
                        not (OUT / "result.json").exists(), "output already has receipts")
                payload[0] = {"variants": variants, "manifest_sha": v2.sha(MANIFEST)}
            except Exception as error:
                payload[0] = {"error": f"{type(error).__name__}: {error}"}
        dist.broadcast_object_list(payload, src=0)
        require("error" not in payload[0], str(payload[0].get("error")))
        variants = payload[0]["variants"]
        manifest_sha = payload[0]["manifest_sha"]
        baseline = baseline_scores(rank)
        replay.memory_gate(dist, torch, rank, "before_load", 22.0)
        policy = resum.make_policy(BASE, rank=32, alpha=64, attention_backend="sdpa")
        require(policy.config.final_logit_softcapping == 30,
                "model logit softcap differs")
        policy, _ = init_qat_fsdp2_policy(policy, BASE)
        policy.eval()
        counts = model_counts(policy)
        require(counts["lora_parameters"] == 43827200 and
                counts["frozen_base_parameters"] == 30697345280 and
                counts["lora_tensor_count"] == 220 and
                policy.lm_head.weight is policy.text_model.embed_tokens.weight,
                "rank32 frozen QAT model differs")
        b_params = [p for name, p in policy.named_parameters()
                    if name.endswith("lora_B.weight")]
        require(len(b_params) == 110 and all(torch.count_nonzero(
                p.to_local() if hasattr(p, "to_local") else p).item() == 0 for p in b_params),
                "zero LoRA state differs")
        v2.atomic_new_json(OUT / f"phase_rank_{rank}_after_load.json", {
            "schema_version": 1, "experiment_id": EXPERIMENT_ID,
            "phase": "after_load",
            "rank": rank, "gpu_uuid": identity["gpu_uuid"],
            "pid": os.getpid(), "start_ticks": v2.self_start_ticks(),
            "manifest_sha256": manifest_sha, "invocation_id": os.environ["INVOCATION_ID"],
            "monotonic_ns": time.monotonic_ns(),
            "initial_bf16_reduced_precision_reduction":
                torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction})
        positions = torch.arange(replay.PROMPT_COUNT, v2.PREFIX_LENGTH,
                                 dtype=torch.long, device="cuda")
        scores, mask_hashes = {}, {}
        original_flag = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        try:
            with torch.no_grad():
                for mode, enabled in MODES:
                    with reduction_mode(torch.backends.cuda.matmul, enabled):
                        for label in (("A", "B") if enabled else
                                      ("A", "B", "B_repeat")):
                            key = f"{mode}_{label}"
                            replay.memory_gate(dist, torch, rank, f"before_{key}", 4.0)
                            require(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
                                    is enabled, "BF16 flag changed before forward")
                            source_label = "B" if label == "B_repeat" else label
                            ids = torch.tensor(variants[source_label], dtype=torch.long,
                                               device="cuda")
                            with v2.mask_capture(policy, torch, len(variants[source_label])) as observed:
                                scores[key] = replay.score(policy, ids, positions, resum)
                            mask_hashes[key] = v2.ids_sha(observed)
                            readback = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
                            phase_receipts(rank, key, scores[key], manifest_sha,
                                           identity["gpu_uuid"],
                                           v2.ids_sha(variants[source_label]),
                                           readback)
                            torch.cuda.empty_cache()
        finally:
            require(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
                    is original_flag, "BF16 flag not restored after probe")
        comparison = compare(scores, baseline)
        archived_masks = json.loads((BASELINE / f"rank_{rank}.json").read_text())["mask_rows"]
        mask_checks = mask_relations(mask_hashes, archived_masks)
        comparison["mask_relations"] = mask_checks
        if comparison["baseline_true_reproduced"] and not mask_checks["true_matches_v2"]:
            comparison["interpretation"] = "baseline_mask_not_reproduced"
        elif (comparison["baseline_true_reproduced"] and
              not mask_checks["false_matches_true_and_repeat"]):
            comparison["interpretation"] = "false_mask_mismatch"
        peak = torch.cuda.max_memory_reserved(rank) / 2**30
        require(peak <= replay.PEAK_ESTIMATE_GIB[rank], "allocator peak exceeds estimate")
        report_path = OUT / f"rank_{rank}.json"
        v2.atomic_new_json(report_path, {
            "id": EXPERIMENT_ID, "rank": rank, "rank_identity": identity,
            "manifest_sha256": manifest_sha, "base_sha256": replay.BASE_SHA,
            "variant_id_sha256": {k: v2.ids_sha(v) for k, v in variants.items()},
            "score_array_sha256": {k: v2.ids_sha(v) for k, v in scores.items()},
            "mask_rows_sha256": mask_hashes,
            "comparison": comparison, "torch_version": torch.__version__,
            "cuda_runtime_version": torch.version.cuda,
            "cudnn_version": torch.backends.cudnn.version(),
            "device_name": torch.cuda.get_device_name(rank),
            "initial_bf16_flag": original_flag,
            "final_bf16_flag": torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
            "attention_backend": "math_sdpa", "optimizer_step": False,
            "qualified_for_optimizer": False, "peak_cuda_reserved_gib": peak})
        gathered = [None] * 6
        dist.all_gather_object(gathered, {"rank": rank,
                                         "report_sha256": v2.sha(report_path),
                                         "baseline_reproduced":
                                             comparison["baseline_true_reproduced"] and
                                             mask_checks["true_matches_v2"],
                                         "baseline_scores_reproduced":
                                             comparison["baseline_true_reproduced"],
                                         "baseline_masks_reproduced":
                                             mask_checks["true_matches_v2"],
                                         "false_masks_match":
                                             mask_checks["false_matches_true_and_repeat"],
                                         "false_repeat_stable":
                                             comparison["false_repeat_max_abs_nats"] <=
                                             BASELINE_MAX_NATS,
                                         "within_mode_A_minus_B":
                                             comparison["within_mode_A_minus_B"],
                                         "scores": scores})
        if rank == 0:
            require(sorted(item["rank"] for item in gathered) == list(range(6)),
                    "rank reports missing")
            v2.atomic_new_json(OUT / "result.json", {
                "id": EXPERIMENT_ID, "manifest_sha256": manifest_sha,
                "ranks": gathered, "optimizer_step": False,
                "cross_architecture": cross_architecture(gathered),
                **interpretation_permission(gathered),
                "qualified_for_optimizer": False,
                "v3_parity_gate": "still_failed_unchanged"})
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    require(not sys.argv[1:], "no arguments accepted")
    run()
