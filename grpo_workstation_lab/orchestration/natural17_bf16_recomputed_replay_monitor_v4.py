"""Original monitor plus exact BF16 source/score checks and parity publication."""

import argparse
import json
import math
import os
from pathlib import Path
import re
import sys
from types import FunctionType

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / "grpo_workstation_lab"
sys.path.insert(0, str(LAB / "adapters"))
import natural17_bf16_recomputed_replay_v4 as candidate
import natural17_recomputed_replay_monitor_v1 as old

prior = old.prior
OUT, UNIT = candidate.OUT, candidate.UNIT
PLAN = OUT / "external_controls_plan.json"
ENTRY_SOURCE_NAMES = (
    "grpo_workstation_lab/orchestration/natural17_bf16_recomputed_replay_exec_v4.py",
    "grpo_workstation_lab/adapters/natural17_bf16_recomputed_replay_v4.py",
    "grpo_workstation_lab/adapters/qat_bf16_recomputed_replay_binding_v3.py",
    "grpo_workstation_lab/adapters/qat_bf16_recomputed_policy_v2.py",
    "grpo_workstation_lab/adapters/qat_chunked_activations_policy_v1.py",
    "grpo_workstation_lab/adapters/qat_chunked_qv_policy_v1.py",
    "grpo_workstation_lab/adapters/gemma_tiled_efficient_training_v2.py",
    "grpo_workstation_lab/adapters/qat_bf16_softcap_binding_v1.py",
    "grpo_workstation_lab/adapters/qat_bf16_softcap_logprobs_v1.py",
)


def clone(function):
    value = FunctionType(function.__code__, globals(), function.__name__, function.__defaults__, function.__closure__)
    value.__kwdefaults__ = function.__kwdefaults__
    return value


_check_plan = clone(old.check_plan)


def check_plan():
    plan, manifest = _check_plan()
    expected_monitor = [str(ROOT / "benchmarks/.venv/bin/python"), str(Path(__file__))]
    if plan.get("monitor_program") != expected_monitor:
        raise RuntimeError("BF16 replay monitor requires the frozen Torch interpreter")
    return plan, manifest
returned_owner = clone(old.returned_owner)
_checked_nested = clone(old.checked_chunked_scores)
_checked_chunked_scores = clone(old._checked_chunked_scores)


def checked_chunked_scores(ns, report, rank, owner, binding, frozen):
    _checked_nested(ns, report, rank, owner, binding, frozen)
    for label in candidate.LABELS:
        saved = json.loads((ns["OUT"] / f"chunked_rank_{rank}_{label}.json").read_text())
        if any(saved.get(k) != v for k, v in {"adapter_dtype": "bfloat16",
                "base_parameter_dtype": "bfloat16", "bf16_adapter_formula_selected": True,
                "model_values_loaded": True, "fsdp_loader": candidate.FACTORY["fsdp_loader"],
                "fsdp_layout": "per_layer_and_root; tied_embedding_unsharded"}.items()):
            raise RuntimeError("Actual BF16 parameter/formula/loader evidence differs")


_namespace = clone(old.monitor_namespace)


def terminal_parity(ns, terminal, owner, manifest):
    if terminal["classification"] not in {"passed_bounded_replay", "failed_numerical_gate"}:
        raise RuntimeError("BF16 parity requires a verified complete replay terminal")
    frozen = candidate.validate_capture(candidate.CAPTURE, manifest)
    ticks = json.loads((ns["OUT"] / "monitor_worker_ticks.json").read_text())["workers"]
    links, passed = [], terminal["classification"] == "passed_bounded_replay"
    for rank, uuid in enumerate(candidate.replay.UUIDS):
        path = ns["OUT"] / f"bf16_policy_rank_{rank}.json"
        raw = json.loads(path.read_text())
        worker = ticks[uuid]
        if (raw.get("rank") != rank or raw.get("gpu_uuid") != uuid
                or raw.get("worker_pid") != worker["pid"] or raw.get("worker_start_ticks") != worker["start_ticks"]
                or raw.get("invocation_id") != owner["invocation_id"]
                or raw.get("manifest_sha256") != owner["manifest_sha256"]
                or raw.get("source_sha256") != candidate.LEARNER_SOURCES
                or raw.get("model_values_loaded") is not True or raw.get("adapter_dtype") != "bfloat16"
                or raw.get("bf16_adapter_formula_selected") is not True
                or raw.get("optimizer_step") is not False or raw.get("backward_measured") is not False
                or raw.get("status") != "raw_scores_complete"):
            raise RuntimeError("Raw BF16 parity worker/source/scope differs")
        for label, count in {"full": 183, "first": 1, "sliding_active": 2, "midpoint": 92}.items():
            witnesses = raw.get("head_output_witnesses_by_label", {}).get(label)
            vocabulary = json.loads((candidate.replay.BASE / "config.json").read_text())["text_config"]["vocab_size"]
            if (raw.get("score_arithmetic") != "head_dtype_softcap_then_float32_log_softmax"
                    or not witnesses or any(w.get("dtype") != "torch.bfloat16"
                        or w.get("device") != f"cuda:{rank}" or w.get("is_meta") is not False
                        or len(w.get("shape", [])) != 2 or w["shape"][1] != vocabulary
                        or not 1 <= w["shape"][0] <= count for w in witnesses)):
                raise RuntimeError("Actual BF16 head/softcap arithmetic witness differs")
            row = raw["raw_scores_by_label"][label]
            saved = json.loads((ns["OUT"] / f"chunked_rank_{rank}_{label}.json").read_text())
            actual = row["learner"]
            if (row.get("actor") != frozen["server_scores"][:count]
                    or row.get("input_ids") != frozen["prompt"] + frozen["generated"][:count]
                    or row.get("action_positions") != frozen["action_positions"][:count]
                    or actual != saved["scores"] or row.get("operator_counts") != saved["operator_counts"]
                    or len(actual) != count or any(type(x) not in (int, float) or not math.isfinite(x) for x in actual)):
                raise RuntimeError("Raw BF16 actor/learner input/score/dispatch differs")
            errors = [abs(a - b) for a, b in zip(actual, row["actor"])]
            passed &= sum(errors) / count <= .02 and max(errors) <= .10
        links.append({"path": str(path), "sha256": candidate.replay.file_sha(path)})
    # Publication follows the original source/journal/empty-cgroup terminal
    # audit. It qualifies initial zero-adapter policy scores only.
    from learner_suffix_discriminator_v2 import atomic_new_json
    atomic_new_json(ns["OUT"] / "bf16_policy_parity.json", {"schema_version": 1,
        "kind": "qat_bf16_recomputed_policy_parity_v1", "status": "pass" if passed else "fail",
        "source_sha256": candidate.LEARNER_SOURCES, "base_sha256": manifest["base_sha256"],
        "adapter_dtype": "bfloat16", "scope": "initial_base_zero_adapters", "model_values_loaded": True,
        "natural17_sha256": manifest["natural17_sha256"], "ranks": links,
        "manifest_sha256": owner["manifest_sha256"], "control_sha256": manifest["control_sha256"],
        "invocation_id": owner["invocation_id"], "optimizer_step": False,
        "backward_measured": False, "target_context_qualified": False})
    if not passed and terminal["classification"] == "passed_bounded_replay":
        terminal = {**terminal, "classification": "failed_bf16_prefix_policy_parity"}
    return terminal


def monitor_namespace():
    ns = _namespace()
    original = ns["terminal_result"]
    def terminal(row, owner, manifest):
        return terminal_parity(ns, original(row, owner, manifest), owner, manifest)
    ns["terminal_result"] = terminal
    return ns


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.dry_run:
        plan, _ = check_plan()
        print(json.dumps({"dry_run": True, "unit": UNIT, "manifest_sha256": plan["manifest_sha256"]}))
    else:
        monitor_namespace()["run"]()
