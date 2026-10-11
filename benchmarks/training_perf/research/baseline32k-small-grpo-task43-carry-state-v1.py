"""Default-off latest task40 zero-skip carry, preserving consumed31 and40.

The original native restore and learner insertion are retained. The new task43
group keeps its own actual identity and neither prior group may be retrained.
"""
import ast
import hashlib
from pathlib import Path
from types import ModuleType

HERE = Path(__file__).resolve().parent
SOURCE = HERE/'baseline32k-small-grpo-task40-carry-state-v1.py'
SOURCE_SHA = 'd166f1744898e6b25ee9eb27ccdfdf38e446b934812bb714ac4d3a29e17d4c8b'
_MODULE = None


def source():
    raw = SOURCE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA:
        raise ValueError('Frozen original carry algorithm changed')
    original = code = raw.decode()
    pairs = [
        ('task40', 'task43'), ('task31', 'task40'),
        ('rich_3468', 'rich_3675'), ('fastapi_9425', 'rich_3468'),
        ('baseline32k-small-grpo-TRAIN31-fullcycle-v4', 'baseline32k-small-grpo-TRAIN40-fullcycle-v5'),
        ('baseline32k_small_TRAIN31_K6_deadline360_20261011_v3', 'baseline32k_small_TRAIN40_K6_20261011_v5'),
        ("OLD_GROUP = 'a3743a9620d509a34bd5fc11dd0f000766e225f2e08286dd460df231ff2062c9'", "OLD_GROUP = 'cd59c26d54c701988ad747a032dc8fd1f65c1d8e381d6da7e649d19bcf21aab4'\nCONSUMED = ['a3743a9620d509a34bd5fc11dd0f000766e225f2e08286dd460df231ff2062c9', OLD_GROUP]"),
        ('ce9d903445ef8e9be72d350110eb530449b1dac7edc3e6b57763733c462c8c35', '2405ed54d5bd28235d75caa65637e987e08b1ffaa18c379c2eb453b234a91f82'),
        ("'restore': WORKER/'restore/learner-result.json', 'parent': WORKER/'full-cycle-parent.json'}", "'restore': WORKER/'restore/learner-result.json', 'parent': WORKER/'full-cycle-parent.json',\n             'state': WORKER/'update/state.json', 'carry': WORKER/'update/prior-skip-carry.json'}"),
        ("and parent['status'] == 'full_cycle_pass' and not parent['cleanup_errors']", "and parent['status'] == 'full_cycle_pass' and not parent['cleanup_errors']\n            and [row[2] for row in docs['state'] if row[:2] == ['str', 'consumed_groups']] == [CONSUMED]\n            and docs['carry']['new_group_sha256'] == OLD_GROUP\n            and docs['carry']['consumed_groups_before_new_update'] == [CONSUMED[0]]\n            and docs['carry']['unchanged_native_restore'] is True"),
        ("'consumed_group_sha256': OLD_GROUP, 'adapter_sha256': ADAPTER,", "'consumed_group_sha256': OLD_GROUP, 'consumed_groups': CONSUMED, 'adapter_sha256': ADAPTER,"),
        ('current_group != OLD_GROUP', 'current_group not in CONSUMED'),
        ('consumed == [OLD_GROUP]', 'consumed == CONSUMED'),
    ]
    counts = []
    for before, after in pairs:
        count = code.count(before)
        if not count or after in code:
            raise ValueError('Carry source seam changed: '+before)
        counts.append(count)
        code = code.replace(before, after)
    inverse = code
    for (before, after), count in reversed(list(zip(pairs, counts))):
        if inverse.count(after) != count:
            raise ValueError('Carry inverse count changed')
        inverse = inverse.replace(after, before)
    if inverse != original:
        raise ValueError('Whole original carry inverse failed')
    ast.parse(code)
    return code


def module():
    global _MODULE
    if _MODULE is None:
        _MODULE = ModuleType('_frozen_original_task43_carry')
        _MODULE.__file__ = str(Path(__file__).resolve())
        exec(compile(source(), str(SOURCE)+':task43', 'exec'), vars(_MODULE))
    return _MODULE


def prior_binding(): return module().prior_binding()
def gate(packet): return module().gate(packet)
def bind(learner, packet): return module().bind(learner, packet)


if __name__ == '__main__':
    print('{"default_off":true,"GPU_Docker_framework_calls":0,"prior_state_restored":false}')
