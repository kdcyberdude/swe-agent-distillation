"""Carry the exact closed task43 zero-skip state to fresh canonical TRAIN46.

Uses the original restore/update insertion. Consumed31,40,43 remain consumed;
no prior actor row or update is repeated, and arithmetic qualification is held.
"""
import ast
import hashlib
import importlib.util
from pathlib import Path
from types import ModuleType

HERE = Path(__file__).resolve().parent
TEMPLATE = HERE/'baseline32k-small-grpo-task43-carry-state-v1.py'
TEMPLATE_SHA = '17a2a713b09db8c0b80ef008343da751ccb746517420e183b1c562082ba9cf90'
_MODULE = None


def source():
    raw = TEMPLATE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != TEMPLATE_SHA:
        raise ValueError('Frozen original skip carry changed')
    spec = importlib.util.spec_from_file_location('_task46_carry_source_basis', TEMPLATE)
    basis = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(basis)
    original = code = basis.source()
    pairs = [
        ('task43', 'task46'), ('task40', 'task43'),
        ('rich_3675', 'requests_7309'), ('rich_3468', 'rich_3675'),
        ('baseline32k-small-grpo-TRAIN40-fullcycle-v5', 'baseline32k-small-grpo-TRAIN43-fullcycle-v8'),
        ('baseline32k_small_TRAIN40_K6_20261011_v5', 'baseline32k_small_TRAIN43_K6_20261011_v8'),
        ("OLD_GROUP = 'cd59c26d54c701988ad747a032dc8fd1f65c1d8e381d6da7e649d19bcf21aab4'", "OLD_GROUP = '793d4c1657b50478a8235369bdaeafaa638a99d5789c91b910ec45b996742a3e'"),
        ("CONSUMED = ['a3743a9620d509a34bd5fc11dd0f000766e225f2e08286dd460df231ff2062c9', OLD_GROUP]", "CONSUMED = ['a3743a9620d509a34bd5fc11dd0f000766e225f2e08286dd460df231ff2062c9', 'cd59c26d54c701988ad747a032dc8fd1f65c1d8e381d6da7e649d19bcf21aab4', OLD_GROUP]"),
        ('2405ed54d5bd28235d75caa65637e987e08b1ffaa18c379c2eb453b234a91f82', 'ab5c046b707d10b8659e24c8842df80913794f7517f715e63e578352eb3251a3'),
        ("docs['carry']['consumed_groups_before_new_update'] == [CONSUMED[0]]", "docs['carry']['consumed_groups_before_new_update'] == CONSUMED[:-1]"),
    ]
    counts = []
    for before, after in pairs:
        count = code.count(before)
        if not count or after in code:
            raise ValueError('Task46 carry source seam changed: '+before)
        counts.append(count)
        code = code.replace(before, after)
    inverse = code
    for (before, after), count in reversed(list(zip(pairs, counts))):
        if inverse.count(after) != count:
            raise ValueError('Task46 carry inverse count changed')
        inverse = inverse.replace(after, before)
    if inverse != original:
        raise ValueError('Whole original carry inverse failed')
    ast.parse(code)
    return code


def module():
    global _MODULE
    if _MODULE is None:
        _MODULE = ModuleType('_original_task46_carry')
        _MODULE.__file__ = str(Path(__file__).resolve())
        exec(compile(source(), str(TEMPLATE)+':task46', 'exec'), vars(_MODULE))
    return _MODULE


def prior_binding(): return module().prior_binding()
def gate(packet): return module().gate(packet)
def bind(learner, packet): return module().bind(learner, packet)


if __name__ == '__main__':
    print('{"default_off":true,"GPU_Docker_framework_calls":0,"prior_state_restored":false}')
