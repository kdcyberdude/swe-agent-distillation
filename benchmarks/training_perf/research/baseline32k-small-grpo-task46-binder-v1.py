"""Default-off TRAIN46 leaves over the frozen task40 binding algorithm.

Only canonical task/reset/control identities change; native snapshot fields are exposed. Original actor, objective,
rewards, request/tool limits and numerical qualification stay unchanged.
"""
import ast
import hashlib
from pathlib import Path
from types import ModuleType

HERE = Path(__file__).resolve().parent
TEMPLATE = HERE/'baseline32k-small-grpo-task40-binder-v1.py'
TEMPLATE_SHA = 'cc7ca078057a5a0f8041a4b264392b1d80f49d1ac224ebc7086589708e085ad0'
_MODULE = None


def source():
    raw = TEMPLATE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != TEMPLATE_SHA:
        raise ValueError('Frozen original task binding changed')
    original = code = raw.decode()
    pairs = [
        ('task40', 'task46'), ('TASK40', 'TASK46'), ('TRAIN40', 'TRAIN46'),
        ('rich_3468', 'requests_7309'),
        ("['task_number'] == 40", "['task_number'] == 46"),
        ('d3463cbf7de5e600c583b7ae4c4e9b69f6a53427e7657b1786503ab329804cd1', 'cf8f38184e2a3d4d4f89ef7028c27fe80b09e5ffe912f19f37585899d368c089'),
        ('ae15db600976a7999d21653002f338d0761b180c', '7407309c8a8a73aa2f4337184025d440bbedab7a'),
        ('fcef37bb822199c9cff89a41d390be13771a5076', '9c4881dc9e15b24186eb7d542752e6c554156222'),
        ('e703f8c71433f626fa299d710cd3fb9bf8432d75', 'f7890cbd98314a186a6498fd4fb191abb424b560'),
        ('4816f22b0297c34872ee22f03098e718fa6f5eaa65e10811ff8a6424b58a4e2c', 'ed5062c000a3885527714e9795f6957f1977831ed0076f4f5e898a12488f8b36'),
        ('084842abdc20442287e4726e7db7bd109f37a9051b0960e9f299ef4e75aaf947', 'd46bed88da84413c78e5271b2f9311fe67d5756c10f4a4120f093194dd09a0cf'),
        ('0f9af10cc5d8397088b47bec1deb6ba729c0a7761a40c10e9e278694ad16832e', '65a6b7d4165dd0ac6a93e54296ac409bf517f56f5e37e4e0f3e44e6f5f472916'),
        ('1eec27b7f4accb4aa9f2b1f3eec78ebab31392bd555cbcfa588c15ac832fe7f0', '1a901246c8f7e9affe5b442bbd124fb843f115d7cc1d730592cb6f76a22e9c9f'),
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
        _MODULE = ModuleType('_frozen_original_task46_binding')
        _MODULE.__file__ = str(Path(__file__).resolve())
        exec(compile(source(), str(TEMPLATE)+':task46', 'exec'), vars(_MODULE))
    return _MODULE


# The original collector consumes these public native snapshot fields.
SOURCE = module().SOURCE
UPSTREAM = module().UPSTREAM


def create_entry(): return module().create_entry()
def task_gate(packet): return module().task_gate(packet)
def module_source(): return module().module_source()
def verify_snapshot_reset(*args, **kwargs): return module().verify_snapshot_reset(*args, **kwargs)
def bind_runner(runner): return module().bind_runner(runner)
def classify(**kwargs): return module().classify(**kwargs)
def source_links(run_dir): return module().source_links(run_dir)


if __name__ == '__main__':
    print('{"default_off":true,"GPU_Docker_framework_calls":0,"task46_actor_outcomes":0}')
