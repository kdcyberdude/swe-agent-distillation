"""Default-off TRAIN43 leaves over the frozen task40 binding algorithm.

Only canonical task/reset/control identities change. Original actor, objective,
rewards, request/tool limits and numerical qualification stay unchanged.
"""
import ast
import hashlib
from pathlib import Path
from types import ModuleType

HERE = Path(__file__).resolve().parent
SOURCE = HERE/'baseline32k-small-grpo-task40-binder-v1.py'
SOURCE_SHA = 'cc7ca078057a5a0f8041a4b264392b1d80f49d1ac224ebc7086589708e085ad0'
_MODULE = None


def source():
    raw = SOURCE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA:
        raise ValueError('Frozen original task binding changed')
    original = code = raw.decode()
    pairs = [
        ('task40', 'task43'), ('TASK40', 'TASK43'), ('TRAIN40', 'TRAIN43'),
        ('rich_3468', 'rich_3675'),
        ("['task_number'] == 40", "['task_number'] == 43"),
        ('d3463cbf7de5e600c583b7ae4c4e9b69f6a53427e7657b1786503ab329804cd1', '7cb07e8147469a56f4233136be8e10df024e102d32e4e351d14882b851b72f70'),
        ('ae15db600976a7999d21653002f338d0761b180c', 'edc6b0a39b6df1c0e26d409bb5c5eda7149b2de6'),
        ('fcef37bb822199c9cff89a41d390be13771a5076', '69c985807ebbd533a8080c95fea0ea38e1c9a058'),
        ('e703f8c71433f626fa299d710cd3fb9bf8432d75', 'da4be81688092b7451ee0c881ffb5fe6cc66378d'),
        ('4816f22b0297c34872ee22f03098e718fa6f5eaa65e10811ff8a6424b58a4e2c', '92406eb6edcde489fa15f2ca5356d740d0bb494d560a4bd5567f369bcb80def4'),
        ('084842abdc20442287e4726e7db7bd109f37a9051b0960e9f299ef4e75aaf947', '465f3c6b5755fe37f17a8e90c007334b530ab1ec951bf576c9ed72261d87560a'),
        ('0f9af10cc5d8397088b47bec1deb6ba729c0a7761a40c10e9e278694ad16832e', 'bf1382930f451cdf9fefd552d4fc393a7c5012f4bea3f82dee01afe3ceb1361a'),
        ('1eec27b7f4accb4aa9f2b1f3eec78ebab31392bd555cbcfa588c15ac832fe7f0', 'aaa58a6b8ed954aea4c9f1ac4709f2ef4393857eb4d9a987efb43ed3ed646ab4'),
    ]
    counts = []
    for before, after in pairs:
        count = code.count(before)
        if not count or after in code:
            raise ValueError('Task binding source seam changed: '+before)
        counts.append(count)
        code = code.replace(before, after)
    inverse = code
    for (before, after), count in reversed(list(zip(pairs, counts))):
        if inverse.count(after) != count:
            raise ValueError('Task binding inverse count changed')
        inverse = inverse.replace(after, before)
    if inverse != original:
        raise ValueError('Whole original task binding inverse failed')
    ast.parse(code)
    return code


def module():
    global _MODULE
    if _MODULE is None:
        _MODULE = ModuleType('_frozen_original_task43_binding')
        _MODULE.__file__ = str(Path(__file__).resolve())
        exec(compile(source(), str(SOURCE)+':task43', 'exec'), vars(_MODULE))
    return _MODULE


def create_entry(): return module().create_entry()
def task_gate(packet): return module().task_gate(packet)
def module_source(): return module().module_source()
def verify_snapshot_reset(*args, **kwargs): return module().verify_snapshot_reset(*args, **kwargs)
def bind_runner(runner): return module().bind_runner(runner)
def classify(**kwargs): return module().classify(**kwargs)
def source_links(run_dir): return module().source_links(run_dir)


if __name__ == '__main__':
    print('{"default_off":true,"GPU_Docker_framework_calls":0,"task43_actor_outcomes":0}')
