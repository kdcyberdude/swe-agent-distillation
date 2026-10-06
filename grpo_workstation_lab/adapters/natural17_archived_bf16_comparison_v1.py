"""CPU-only comparison of frozen NATURAL17 and partial BF16-shape scores."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import learner_suffix_discriminator_v2 as suffix
import natural17_learner_replay_v1 as natural
import replay_v3_first as replay

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / "grpo_workstation_lab"
CURRENT = LAB / "experiments/NATURAL17LEARNERREPLAY6"
ARCHIVE = LAB / "experiments/LEARNERBF16SHAPEV1"
OUTPUT = LAB / "experiments/NATURAL17ARCHIVEDBF16COMPARE1.json"


def compare(left, right):
    replay._require(len(left) == len(right) and len(left) > 0,
                    "score arrays differ in length")
    absolute = [abs(a - b) for a, b in zip(left, right)]
    return {"count": len(absolute), "mean_absolute_nats": sum(absolute) / len(absolute),
            "max_absolute_nats": max(absolute),
            "worst_action_index_zero_based": absolute.index(max(absolute))}


def analyze():
    case, original = natural.validate_capture(), replay.validate_capture()
    replay._require(case["prompt"] == original["prompt"] and
                    case["generated"] == original["generated"],
                    "archived and NATURAL17 IDs differ")
    variants = suffix.plan(original)
    summary = json.loads((CURRENT / "replay.json").read_text())
    manifest_sha = replay.file_sha(CURRENT / "manifest.json")
    archive_sha = replay.file_sha(ARCHIVE / "manifest.json")
    replay._require(summary["replay_manifest_sha256"] == manifest_sha and
                    summary["optimizer_step"] is False and
                    sorted(row["rank"] for row in summary["rank_results"]) == list(range(6)),
                    "current no-update summary identity differs")
    files = {path: replay.file_sha(ROOT / path) for path in (
        "grpo_workstation_lab/experiments/NATURAL17LEARNERREPLAY6/manifest.json",
        "grpo_workstation_lab/experiments/NATURAL17LEARNERREPLAY6/replay.json",
        "grpo_workstation_lab/experiments/LEARNERBF16SHAPEV1/manifest.json",
        "grpo_workstation_lab/experiments/LEARNERBF16SHAPEV1/launch.json",
        "grpo_workstation_lab/reports/learner_bf16_shape_v1_attempt2_terminal_review.md")}
    ranks = []
    for rank in range(6):
        path = CURRENT / f"rank_{rank}.json"
        report_sha = replay.file_sha(path)
        saved = next(row for row in summary["rank_results"] if row["rank"] == rank)
        report = json.loads(path.read_text())
        replay._require(saved["rank_report_sha256"] == report_sha and
                        report["rank_identity"]["gpu_uuid"] == replay.UUIDS[rank] and
                        report["replay_manifest_sha256"] == manifest_sha and
                        report["local_base_sha256"] == replay.BASE_SHA and
                        report["optimizer_step"] is False,
                        "current rank/hash provenance differs")
        latest = report["comparison"]["learner_raw_logprobs"][:suffix.SHARED_COUNT]
        phases = {}
        files[str(path.relative_to(ROOT))] = report_sha
        for label in ("true_A", "true_B", "false_A"):
            path = ARCHIVE / f"phase_scores_rank_{rank}_{label}.json"
            receipt = json.loads(path.read_text())
            scores = receipt["scores"]
            replay._require(receipt["experiment_id"] == "LEARNERBF16SHAPEV1" and
                            receipt["rank"] == rank and receipt["label"] == label and
                            receipt["gpu_uuid"] == replay.UUIDS[rank] and
                            receipt["manifest_sha256"] == archive_sha and
                            len(scores) == suffix.SHARED_COUNT and
                            suffix.ids_sha(scores) == receipt["score_array_sha256"] and
                            suffix.ids_sha(variants[label[-1]]) == receipt["variant_id_sha256"] and
                            receipt["bf16_reduced_precision_reduction_readback"] is
                            label.startswith("true_"), "archived phase/hash provenance differs")
            marker = ARCHIVE / f"phase_rank_{rank}_after_{label}.json"
            marker_row = json.loads(marker.read_text())
            replay._require(all(marker_row[key] == receipt[key] for key in (
                "rank", "label", "pid", "start_ticks", "invocation_id", "gpu_uuid",
                "manifest_sha256", "score_array_sha256", "variant_id_sha256")),
                "archived score/marker binding differs")
            files[str(path.relative_to(ROOT))] = replay.file_sha(path)
            files[str(marker.relative_to(ROOT))] = replay.file_sha(marker)
            phases[label] = {
                "versus_natural17_server_first92": compare(scores, case["server_scores"][:92]),
                "versus_current_full_learner_first92": compare(scores, latest)}
        ranks.append({"rank": rank, "gpu_uuid": replay.UUIDS[rank], "phases": phases})
    return {"schema_version": 1, "classification": "saved_partial_score_comparison_only",
            "source_sha256": files, "analysis_source_sha256": replay.file_sha(Path(__file__)),
            "identical_prompt_and_generated_ids": True,
            "original_vs_natural17_server": compare(original["server_scores"], case["server_scores"]),
            "rank_results": ranks, "gpu_work": False, "optimizer_step": False,
            "limits_unchanged": {"mean_absolute_nats": 0.02, "max_absolute_nats": 0.10},
            "limitations": ["Only first 92 action scores in archived BF16 phases.",
                "False-B and False-B-repeat were never saved; their outcome is unknown.",
                "False-A is a shorter sequence than the full 183-action replay.",
                "Flag sensitivity cannot establish a complete server/learner repair."],
            "interpretation": "Current full learner reproduces archived True-B exactly. Saved False-A still fails server maximum on both GPU types. An unchanged True replay is uninformative; a False-B repair remains untested."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    result = analyze()
    if args.write:
        with OUTPUT.open("x") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
    print(json.dumps({"output": str(OUTPUT) if args.write else None,
                      "ranks_checked": len(result["rank_results"]),
                      "interpretation": result["interpretation"]}, indent=2))
