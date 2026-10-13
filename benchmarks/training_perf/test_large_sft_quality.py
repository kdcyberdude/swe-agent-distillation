"""CPU regressions for holdout separation and evaluation state preservation."""
from copy import deepcopy
import hashlib
import json
import random
from types import SimpleNamespace

import pytest
import torch

from benchmarks.training_perf import large_sft_quality as quality


def fixture():
    examples = []
    for index in range(44):
        targets = 64 if index < 43 else 98
        examples.append(dict(example_id=str(index), input_ids=[1]*(targets+1),
            loss_start=1, target_tokens=targets, evaluation_only=True, family="test",
            source=dict(repo=f"heldout/repo{index}", instance_id=f"heldout-{index}")))
    return dict(format="sft_quality_eval_v1", role="evaluation_only", examples=examples,
                global_target_tokens=2850)


def test_omitted_quality_fixture_is_a_noop():
    assert quality.evaluate(dict(plan={})) is None


@pytest.mark.parametrize("key", ["repo", "instance_id"])
def test_source_leakage_is_rejected_independently(key):
    heldout = fixture()
    training = dict(examples=[dict(source=dict(repo="train/repo", instance_id="train-1"))])
    quality.validate_disjoint(heldout, training)
    changed = deepcopy(training)
    changed["examples"][0]["source"][key] = heldout["examples"][0]["source"][key]
    with pytest.raises(ValueError, match=key):
        quality.validate_disjoint(heldout, changed)


def test_pinned_fixture_and_declared_holdout_counts(tmp_path):
    heldout = tmp_path / "evaluation.json"
    training = tmp_path / "training.json"
    raw = json.dumps(fixture()).encode()
    heldout.write_bytes(raw)
    training.write_text(json.dumps(dict(examples=[dict(source=dict(repo="train/r", instance_id="train-1"))])))
    plan = dict(inputs=str(training), quality_fixture=dict(path=str(heldout), sha256=hashlib.sha256(raw).hexdigest()))
    actual, training_sha = quality.load_fixture(plan)
    assert len(actual["examples"]) == 44
    assert training_sha == hashlib.sha256(training.read_bytes()).hexdigest()
    heldout.write_bytes(raw + b"\n")
    with pytest.raises(ValueError, match="SHA256"):
        quality.load_fixture(plan)
    changed = fixture()
    changed["global_target_tokens"] = 2849
    raw = json.dumps(changed).encode()
    heldout.write_bytes(raw)
    plan["quality_fixture"]["sha256"] = hashlib.sha256(raw).hexdigest()
    with pytest.raises(ValueError, match="2850"):
        quality.load_fixture(plan)


def training_state():
    policy = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Dropout(.5))
    policy.train()
    policy[0].eval()  # Restore individual modes, not only the root flag.
    optimizer = torch.optim.AdamW(policy.parameters(), lr=1e-5)
    policy(torch.ones(1, 2)).sum().backward()
    optimizer.step()
    config = SimpleNamespace(use_cache=True)
    scorer = quality._load(quality.RESEARCH / "sft_quality_nll_v1.py", "quality_test_scorer")
    return policy, optimizer, config, scorer.state_digest


@pytest.mark.parametrize("raise_inside", [False, True])
def test_evaluation_preserves_existing_gradients_adam_modes_and_rng(raise_inside):
    policy, optimizer, config, digest = training_state()
    before = digest(policy, optimizer)
    modes = [module.training for module in policy.modules()]
    cpu_rng, python_rng = torch.get_rng_state().clone(), random.getstate()

    class EvaluationFailure(Exception):
        pass

    try:
        with quality.preserve_state(torch, policy, optimizer, config, digest, devices=[]):
            assert not torch.is_grad_enabled()
            assert not any(module.training for module in policy.modules())
            assert config.use_cache is False
            policy(torch.randn(3, 2))
            random.random()
            if raise_inside:
                raise EvaluationFailure
    except EvaluationFailure:
        assert raise_inside
    assert digest(policy, optimizer) == before
    assert [module.training for module in policy.modules()] == modes
    assert config.use_cache is True
    assert torch.equal(torch.get_rng_state(), cpu_rng)
    assert random.getstate() == python_rng


@pytest.mark.parametrize("mutation", ["parameter", "gradient", "Adam"])
def test_evaluation_detects_training_state_mutation(mutation):
    policy, optimizer, config, digest = training_state()
    parameter = next(policy.parameters())
    with pytest.raises(RuntimeError, match="mutated"):
        with quality.preserve_state(torch, policy, optimizer, config, digest, devices=[]):
            target = {"parameter": parameter, "gradient": parameter.grad,
                      "Adam": optimizer.state[parameter]["exp_avg"]}[mutation]
            target.add_(1)
    assert policy.training and config.use_cache
