"""CPU tensor stubs/fixture guards only; no loaded-policy quality evaluation."""
from contextlib import contextmanager, nullcontext
import copy
import json
from pathlib import Path
import random
from types import SimpleNamespace
import unittest

import torch
from torch import nn

import prepare_sft_quality_inputs_v1 as prepare
import sft_quality_nll_v1 as quality

torch.set_num_threads(2)


def example(index, ids, start, repo="owner/repo", family="general_repair"):
    return {"example_id": str(index), "input_ids": ids, "loss_start": start,
        "target_tokens": len(ids) - start, "evaluation_only": True,
        "source": {"instance_id": f"external-{index}", "repo": repo}, "family": family}


def fixture(examples):
    return {"format": "sft_quality_eval_v1", "role": "evaluation_only", "examples": examples,
        "unique_instances": len({e["source"]["instance_id"] for e in examples}),
        "global_input_tokens": sum(len(e["input_ids"]) for e in examples),
        "global_target_tokens": sum(e["target_tokens"] for e in examples),
        "tokens_and_masks_sha256": quality.token_digest(examples)}


class StubPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(19)
        self.states = nn.Parameter(torch.randn(9, 3, dtype=torch.bfloat16) * 7)
        self.head = nn.Linear(3, 9, bias=False, dtype=torch.bfloat16)
        self.config = SimpleNamespace(use_cache=True, final_logit_softcapping=4.)
        self.calls, self.no_grad_flags, self.training_flags = [], [], []

    def hidden(self, ids):
        self.calls.append(ids.tolist())
        self.no_grad_flags.append(not torch.is_grad_enabled())
        self.training_flags.append(self.training)
        torch.rand(1); random.random()
        return self.states[:len(ids)]


class QualityTests(unittest.TestCase):
    def score(self, policy, document, **kwargs):
        return quality.score_local(policy, document, hidden=policy.hidden, head=policy.head,
            config=policy.config, device="cpu", native_context=lambda: nullcontext(), **kwargs)

    def test_fp32_before_softcap_and_correct_preceding_positions(self):
        policy = StubPolicy()
        document = fixture([example(0, [1, 2, 3, 4, 5, 6, 2], 4)])
        records = self.score(policy, document)
        positions = torch.arange(4, 7)
        logits = policy.head(policy.states[positions - 1])
        targets = torch.tensor([5, 6, 2]).unsqueeze(-1)
        direct = torch.log_softmax(torch.tanh(logits.float() / 4.) * 4., -1).gather(-1, targets).squeeze(-1)
        wrong_grpo = torch.log_softmax((torch.tanh(logits / 4.) * 4.).float(), -1).gather(-1, targets).squeeze(-1)
        self.assertEqual(records[0]["nll_sum"], float(-direct.detach().double().sum()))
        self.assertGreater(float((direct - wrong_grpo).detach().abs().max()), 1e-5)
        self.assertEqual(records[0]["target_tokens"], 3)
        self.assertEqual(policy.no_grad_flags, [True])
        self.assertEqual(policy.training_flags, [False])
        self.assertTrue(all(p.grad is None for p in policy.parameters()))

    def test_modes_rng_gradients_adam_and_native_context_restored(self):
        policy = StubPolicy(); policy.head.eval()
        optimizer = torch.optim.AdamW(policy.parameters(), lr=1e-5)
        sum(p.float().sum() for p in policy.parameters()).backward(); optimizer.step()
        before = quality.state_digest(policy, optimizer)
        rng, python_rng = torch.get_rng_state().clone(), random.getstate()
        callback = {"value": "candidate"}
        @contextmanager
        def native():
            original = callback["value"]; callback["value"] = "native"
            try:
                yield
            finally:
                callback["value"] = original
        quality.score_local(policy, fixture([example(0, [1, 2, 3, 4], 2)]),
            hidden=policy.hidden, head=policy.head, config=policy.config, device="cpu",
            native_context=native, optimizer=optimizer)
        self.assertEqual(quality.state_digest(policy, optimizer), before)
        self.assertTrue(policy.training); self.assertFalse(policy.head.training)
        self.assertTrue(policy.config.use_cache)
        self.assertTrue(torch.equal(torch.get_rng_state(), rng)); self.assertEqual(random.getstate(), python_rng)
        self.assertEqual(callback["value"], "candidate")
        def failing_hidden(ids):
            policy.hidden(ids)
            raise ValueError("injected evaluator failure")
        with self.assertRaisesRegex(ValueError, "injected"):
            quality.score_local(policy, fixture([example(0, [1, 2, 3, 4], 2)]),
                hidden=failing_hidden, head=policy.head, config=policy.config, device="cpu",
                native_context=native, optimizer=optimizer)
        self.assertEqual(quality.state_digest(policy, optimizer), before)
        self.assertTrue(policy.training); self.assertFalse(policy.head.training)
        self.assertTrue(torch.equal(torch.get_rng_state(), rng)); self.assertEqual(callback["value"], "candidate")

    def test_target_weighting_task_repo_and_family_aggregation(self):
        document = fixture([example(0, [1, 2, 3, 4], 1), example(1, [2, 3], 1),
            example(2, [1, 2, 3], 1, repo="other/repo", family="api_contract")])
        records = self.score(StubPolicy(), document)
        for record, value in zip(records, [6., 10., 6.]):
            record["nll_sum"] = value
        result = quality.aggregate_nll(records, document)
        self.assertEqual(result["target_tokens"], 6)
        self.assertEqual(result["nll"], 22/6)
        self.assertEqual(result["per_repo"]["owner/repo"]["nll"], 4.)
        self.assertEqual(result["per_task"]["external-0"]["nll"], 2.)
        self.assertEqual(result["per_family"]["api_contract"]["nll"], 3.)
        self.assertEqual(result["macro_task_nll"], 5.)
        self.assertNotEqual(result["nll"], result["macro_task_nll"])

    def test_collective_padding_calls_are_executed_but_never_weighted(self):
        document = fixture([example(0, [1, 2, 3, 4], 1), example(1, [2, 3], 1)])
        policy = StubPolicy()
        records = [r for rank in range(3) for r in self.score(policy, document, rank=rank, world_size=3)]
        result = quality.aggregate_nll(records, document, world_size=3)
        self.assertEqual(len(policy.calls), 3)
        self.assertEqual(result["real_examples"], 2)
        self.assertEqual(result["padding_forward_calls"], 1)
        self.assertEqual(result["target_tokens"], 4)
        bad = copy.deepcopy(records); bad[-1]["target_tokens"] = 3
        with self.assertRaisesRegex(ValueError, "Padding"):
            quality.aggregate_nll(bad, document, world_size=3)
        with self.assertRaisesRegex(ValueError, "forward calls"):
            quality.aggregate_nll(records[:-1], document, world_size=3)

    def test_mask_digest_roles_source_leakage_and_duplicate_guards(self):
        document = fixture([example(0, [1, 2, 3, 4], 2)])
        for key, value in (("role", "training_only"), ("tokens_and_masks_sha256", "changed")):
            bad = copy.deepcopy(document); bad[key] = value
            with self.assertRaises(ValueError):
                quality.validate_fixture(bad)
        bad = copy.deepcopy(document); bad["examples"][0]["loss_start"] = 0
        with self.assertRaisesRegex(ValueError, "mask"):
            quality.validate_fixture(bad)
        bad = fixture(document["examples"] * 2)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            quality.validate_fixture(bad)
        source = {"dataset_id": "external", "revision": "a" * 40, "record_id": "record-a",
                  "instance_id": "task-a", "repo": "owner/repo"}
        safe = {**source, "record_id": "record-b", "instance_id": "task-b", "repo": "other/repo"}
        prepare.disjoint([source], [safe])
        for key in ("record_id", "instance_id", "repo"):
            bad = {**safe, key: source[key]}
            with self.assertRaisesRegex(ValueError, "overlap"):
                prepare.disjoint([source], [bad])

    def test_accelerator_without_explicit_rng_context_rejected_before_forward(self):
        policy = StubPolicy()
        with self.assertRaisesRegex(ValueError, "RNG preservation"):
            quality.score_local(policy, fixture([example(0, [1, 2, 3], 1)]),
                hidden=policy.hidden, head=policy.head, config=policy.config, device="cuda",
                native_context=lambda: nullcontext())
        self.assertEqual(policy.calls, [])

    def test_actual_prepared_fixtures_schedule_and_counts(self):
        directory = Path(__file__).with_name("sft-quality-preparation-v1")
        evaluation = json.loads((directory / "sft_quality_holdout44_v1.json").read_text())
        training = json.loads((directory / "sft_31b_short_varying_quality_v1.json").read_text())
        self.assertEqual(len(quality.validate_fixture(evaluation)), 44)
        self.assertEqual(evaluation["global_target_tokens"], 2850)
        self.assertEqual(max(len(e["input_ids"]) for e in evaluation["examples"]), 3102)
        sys_path = str(prepare.ROOT / "benchmarks/training_perf")
        import sys
        sys.path.insert(0, sys_path)
        from varying_input import BatchSchedule
        schedule = BatchSchedule(training)
        self.assertEqual(schedule.totals(6), {"global_input_tokens": 58910, "global_target_tokens": 2365})
        self.assertEqual([schedule.index(i) for i in range(1, 7)], list(range(6)))
        self.assertTrue(all(not e["evaluation_only"] for b in training["batches"] for e in b["examples"]))
        prepare.disjoint([e["source"] for b in training["batches"] for e in b["examples"]],
                         [e["source"] for e in evaluation["examples"]])


if __name__ == "__main__":
    unittest.main(verbosity=2)
