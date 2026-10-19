"""Original caps and failure handling in the diagnostic mean verifier."""
import ast
import importlib.util
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent


def test_original_mean_caps_and_exact_zero(monkeypatch):
    monkeypatch.syspath_prepend(str(HERE))
    spec = importlib.util.spec_from_file_location('pipeline_verify_test', HERE/'small_sft_peer_pipeline_verify.py')
    module = importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    ref = torch.tensor([1., -2., 0., 0.], dtype=torch.float64)
    assert module.metric(torch, ref*1.019, ref)['passed']
    assert not module.metric(torch, ref*1.021, ref)['passed']
    assert module.metric(torch, torch.zeros(3), torch.zeros(3))['passed']
    assert not module.metric(torch, torch.ones(3), torch.zeros(3))['passed']
    assert not module.metric(torch, torch.full((3,), float('nan')), torch.ones(3))['passed']
    reference = torch.ones(10000)
    candidate = reference.clone();candidate[0] += .201
    assert not module.metric(torch, candidate, reference)['passed']


def test_verifier_is_warmup_only_and_keeps_native_averaging():
    tree = ast.parse((HERE/'small_sft_peer_pipeline_verify.py').read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef))
    average = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'average')
    assert isinstance(average.body[0], ast.If)
    assert ast.unparse(average.body[0].test) == 'self.averages'
    assert ast.unparse(average.body[0].body[0]) == 'return super().average(torch, dist, parameters)'
    assert ast.unparse(average).count('super().average(torch, dist, parameters)') == 2
    assert not any(isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)
                   and n.func.attr in ('backward','step') for n in ast.walk(average))
