"""CPU-only checks for the frozen v3 FIRST replay; never import CUDA."""

import json
from pathlib import Path
import sys

import pytest

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / "adapters"))
import replay_v3_first as replay


def test_frozen_capture_action_only_mask_and_positions():
    case = replay.validate_capture()
    assert len(case["prompt"]) == 1302
    assert len(case["generated"]) == len(case["server_scores"]) == 183
    assert case["action_positions"] == list(range(1302, 1485))
    assert case["action_mask"] == [0] * 1302 + [1] * 183
    assert case["context"]["preceding_tool_messages"] == 0
    assert case["context"]["copied_summary_tokens"] == 0


def test_replay_code_pins_are_current(tmp_path, monkeypatch):
    manifest = replay.validate_code_pins()
    assert len(manifest["code_sha256"]) == 5
    changed = json.loads(replay.RUN_MANIFEST.read_text())
    changed["code_sha256"]["benchmarks/resum_training.py"] = "0" * 64
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(changed))
    monkeypatch.setattr(replay, "RUN_MANIFEST", path)
    with pytest.raises(ValueError, match="replay source changed"):
        replay.validate_code_pins()


def test_input_action_hash_link_rejects_mutation(tmp_path, monkeypatch):
    mutated = json.loads(replay.INPUT.read_text())
    mutated["prompt_token_ids"][0] += 1
    path = tmp_path / "mutated.json"
    path.write_text(json.dumps(mutated))
    monkeypatch.setattr(replay, "INPUT", path)
    with pytest.raises(ValueError, match="frozen contract/input/action bytes changed"):
        replay.validate_capture()


def test_action_comparison_no_pooled_rank_pass():
    server = [-1.0] * replay.ACTION_COUNT
    good = replay.compare_scores(server, [-1.01] * replay.ACTION_COUNT)
    assert good["within_predeclared_limits"]
    assert len(good["learner_raw_logprobs"]) == replay.ACTION_COUNT
    assert not any(good["learner_ratio_outside_clip_at_0p2"])
    bad = replay.compare_scores(server, [-1.0] * (replay.ACTION_COUNT - 1) + [-1.11])
    assert bad["mean_absolute_nats"] < .02
    assert bad["max_absolute_nats"] > .10
    assert not bad["within_predeclared_limits"]
    with pytest.raises(ValueError, match="nonfinite"):
        replay.compare_scores(server, [float("nan")] * replay.ACTION_COUNT)


def test_predeclared_prefixes_and_shared_suffix_limits():
    assert replay.PREFIX_ACTION_INDICES == {"first": 0, "sliding_active": 1,
                                            "midpoint": 91, "last": 182}
    full = [-1.0] * replay.ACTION_COUNT
    result = replay.compare_prefix(full, [-1.0] * 92, 91)
    assert result["shared_action_count"] == 92
    assert result["within_predeclared_limits"]
    bad = replay.compare_prefix(full, [-1.0] * 91 + [-1.11], 91)
    assert not bad["within_predeclared_limits"]
    with pytest.raises(ValueError, match="missing"):
        replay.compare_prefix(full, [-1.0], 91)


def test_coordinated_memory_gate_aborts_if_one_rank_low():
    class FakeCuda:
        def synchronize(self, rank):
            pass
        def mem_get_info(self, rank):
            return 10 * 2**30, 24 * 2**30
        def memory_allocated(self, rank):
            return 1 * 2**30
        def memory_reserved(self, rank):
            return 2 * 2**30
    class FakeTorch:
        cuda = FakeCuda()
    class FakeDist:
        def all_gather_object(self, rows, local):
            for index in range(6):
                rows[index] = dict(local, rank=index,
                                   free_gib=1 if index == 4 else local["free_gib"])
    with pytest.raises(ValueError, match="coordinated before_load"):
        replay.memory_gate(FakeDist(), FakeTorch(), 0, "before_load", 5.0)


def test_six_rank_gate_failure_is_explicit_and_preserves_receipts():
    rows = [{"rank": index, "parity_pass": True, "suffix_sample_pass": True,
             "rank_report_sha256": str(index)} for index in range(6)]
    assert replay.summarize_rank_results(rows)["status"] == "passed_bounded_replay"
    rows[4]["parity_pass"] = False
    failed = replay.summarize_rank_results(rows)
    assert failed["status"] == "failed_numerical_gate"
    assert failed["rank_results"] == rows
    assert not failed["all_six_per_rank_action_parity_pass"]
    with pytest.raises(ValueError, match="numerical gate failed"):
        replay.require_bounded_pass(failed)
    rows[4]["parity_pass"] = True
    rows[1]["suffix_sample_pass"] = False
    assert replay.summarize_rank_results(rows)["status"] == "failed_numerical_gate"
