"""Read-only saved-artifact diagnosis of APV3 FIRST selected-score outliers."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import struct

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / "grpo_workstation_lab"
CAPTURE = LAB / "experiments/APV3FIRST5090ZERO0/capture"
REPLAY = LAB / "experiments/APV3FIRSTREPLAY0"
RAWMAP = LAB / "experiments/APV3RAWMAP0/result.json"
ACTION_SHA = "2f41fe1405bf30f07aa3268fac41ba4680eb76147c44ef05da58b3f81302b3d2"
RESPONSE_SHA = "8026a3726c35ccae77558e993c208f7d6782158a90424d776451fa547af5c8b7"
RAWMAP_SHA = "be075f7724797cbbb7bca5bc42093e26214f541213445d825228b395437c21fe"
INDICES = (88, 103, 147, 156)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def bits(number: float) -> bytes:
    return struct.pack("!d", number)


def analyze() -> dict:
    action_path = CAPTURE / "action_capture.json"
    response_path = CAPTURE / "action.response.body"
    require(sha(action_path) == ACTION_SHA and sha(response_path) == RESPONSE_SHA,
            "frozen FIRST capture or raw response changed")
    capture = json.loads(action_path.read_text())
    response = json.loads(response_path.read_text())
    require(sha(RAWMAP) == RAWMAP_SHA, "independent raw-map result changed")
    rawmap = json.loads(RAWMAP.read_text())
    require(rawmap.get("ordered_id_and_score_bits_match_raw_capture_and_six_rank_server_arrays") is True and
            rawmap.get("response_body_sha256") == RESPONSE_SHA and
            rawmap.get("action_capture_sha256") == ACTION_SHA,
            "independent raw-map receipt differs")
    action = capture["action"]
    ids = action["generated_token_ids"]
    server = action["selected_raw_model_logprobs"]
    rows = response["choices"][0]["logprobs"]["content"]
    require(len(ids) == len(server) == len(rows) == 183 and
            all(row["token"] == f"token_id:{token}" and
                bits(row["logprob"]) == bits(score)
                for token, score, row in zip(ids, server, rows)),
            "raw response ID/score alignment differs")
    action_ids_sha = hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()
    ranks = []
    for rank in range(6):
        path = REPLAY / f"rank_{rank}.json"
        require(sha(path) == rawmap["rank_report_sha256"][str(rank)],
                f"rank {rank} report changed")
        record = json.loads(path.read_text())
        comparison = record["comparison"]
        learner = comparison["learner_raw_logprobs"]
        require(record["rank"] == rank and
                record["action_token_ids_sha256"] == action_ids_sha and
                record["prompt_length"] == 1302 and
                record["generated_action_count"] == 183 and len(learner) == 183 and
                all(bits(a) == bits(b) for a, b in
                    zip(comparison["server_raw_logprobs"], server)) and
                all(math.isfinite(x) for x in learner),
                f"rank {rank} score or context differs")
        deltas = [new - old for old, new in zip(server, learner)]
        ranks.append({"rank": rank, "physical_index": record["rank_identity"]["physical_index"],
                      "gpu_class": "5090" if rank in (0, 1, 5) else "4090",
                      "learner": learner, "delta": deltas,
                      "mean_absolute_nats": sum(map(abs, deltas)) / 183,
                      "max_absolute_nats": max(map(abs, deltas)),
                      "outliers_over_0p10": [i for i, value in enumerate(deltas)
                                              if abs(value) > 0.10]})
    for group in ((0, 1, 5), (2, 3, 4)):
        require(all(ranks[i]["learner"] == ranks[group[0]]["learner"] for i in group),
                "within-GPU-class saved learner scores differ")
    selected = []
    for index in INDICES:
        selected.append({"action_index": index, "absolute_token_position": 1302 + index,
                         "prefix_input_length": 1303 + index,
                         "token_id": ids[index], "server_raw_logprob": server[index],
                         "learner_5090": ranks[0]["learner"][index],
                         "learner_4090": ranks[2]["learner"][index],
                         "delta_5090": ranks[0]["delta"][index],
                         "delta_4090": ranks[2]["delta"][index],
                         "cross_arch_learner_delta": ranks[2]["learner"][index] -
                                                      ranks[0]["learner"][index]})
    return {"schema_version": 1, "scope": "saved CPU artifacts only",
            "action_capture_sha256": ACTION_SHA, "raw_response_sha256": RESPONSE_SHA,
            "rawmap_result_sha256": sha(RAWMAP), "replay_status":
            json.loads((REPLAY / "replay.json").read_text())["status"],
            "prompt_ids": 1302, "action_ids": 183,
            "selected": selected,
            "gpu_groups": [{key: row[key] for key in ("rank", "gpu_class", "mean_absolute_nats",
                                                   "max_absolute_nats", "outliers_over_0p10")}
                           for row in (ranks[0], ranks[2])],
            "proposed_probe": {"type": "same_frozen_ids_no_update_prefix_vs_full_head_trace",
                "ranks": [0, 2], "action_indices": list(INDICES),
                "full_input_length": 1485,
                "prefix_input_lengths": [1303 + i for i in INDICES],
                "per_index_fields": ["exact_input_ids_sha256", "absolute_position",
                    "target_token_id", "full_and_sliding_mask_row_hash_and_allowed_bounds",
                    "selected_pre_softcap_logit", "selected_post_softcap_logit",
                    "full_vocab_post_softcap_logsumexp", "selected_raw_logprob"],
                "optimizer_step": False, "parity_gate_changed": False},
            "cause_located_from_saved_scores": False,
            "qualified_for_optimizer": False}


if __name__ == "__main__":
    print(json.dumps(analyze(), indent=2))
