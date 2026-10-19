"""Only the inner pipeline hint changes; original arithmetic/body/order remains."""
import ast
import importlib.util
import inspect
from pathlib import Path

import pytest

from benchmarks.training_perf import small_sft_forward_pipeline as candidate

HERE = Path(__file__).resolve().parent


def test_exact_inverse_and_identical_arithmetic_loop_body():
    original = candidate.native().SOURCE
    changed = candidate.source()
    assert changed.replace(candidate.AFTER, candidate.BEFORE, 1) == original
    a,b = ast.parse(original),ast.parse(changed)
    old = next(n for n in ast.walk(a) if isinstance(n,ast.For) and ast.unparse(n.target)=='part')
    new = next(n for n in ast.walk(b) if isinstance(n,ast.For) and ast.unparse(n.target)=='part')
    assert ast.dump(ast.Module(body=old.body,type_ignores=[])) == ast.dump(ast.Module(body=new.body,type_ignores=[]))
    assert ast.dump(old.iter.args[0]) == ast.dump(new.iter.args[0])
    assert ast.unparse(new.iter.func)=='tl.range' and len(new.iter.keywords)==1
    assert new.iter.keywords[0].arg=='num_stages' and new.iter.keywords[0].value.value==2
    assert original.count('tl.dot(')==changed.count('tl.dot(')==2
    assert 'score=tl.dot(q,k,score)' in changed and 'probability.to(tl.bfloat16)' in changed
    assert 'out_dtype=tl.float16' not in changed
    with pytest.raises(ValueError,match='Exact'):
        candidate.rewrite(changed)


def test_full_length_probe_keeps_both_bracketing_controls(monkeypatch):
    monkeypatch.syspath_prepend(str(HERE))
    spec = importlib.util.spec_from_file_location('pipeline_forward_probe_test',HERE/'small_sft_forward_pipeline_probe.py')
    module = importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    source = inspect.getsource(module.parent.main)
    changed = module.rewrite(source)
    restored = changed.replace('import small_sft_forward_pipeline as candidate',
        'import small_sft_forward_resources as candidate',1).replace('native_cases = {}',
        "native_cases = {'native_w16': (64, 16), 'native_m32w8': (32, 8), 'native_m32w16': (32, 16)}",1)
    assert restored == source
    assert "'control_before'" in changed and "'control_after'" in changed
    assert candidate.CONFIGS=={'inner2':(64,64,8,512,False)}
    compile(changed,'forward_pipeline_probe','exec')
