"""Default-off TRAIN46 reset/grader leaves over the frozen task40 preparation.

Original reset and verifier algorithms are retained. Root authorized CPU44
reset30s/1GiB and CPU43 grader120s with original8GiB Docker on CPU43–44.
"""
import argparse
import ast
import hashlib
from pathlib import Path
from types import ModuleType

HERE = Path(__file__).resolve().parent
SOURCE = HERE/'baseline32k-small-grpo-task40-prepare-v1.py'
SOURCE_SHA = '825ca560f57a6e97cf6427d3f9fe24e0db2775555ed152781e2d3b6082418da9'
SELECTION = HERE/'baseline32k-small-grpo-task46-selection-v1.json'
SELECTION_SHA = 'd46bed88da84413c78e5271b2f9311fe67d5756c10f4a4120f093194dd09a0cf'


def source():
    raw = SOURCE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA:
        raise ValueError('Frozen original preparation changed')
    original = code = raw.decode()
    pairs = [
        ('task40', 'task46'), ('TASK40', 'TASK46'), ('TRAIN40', 'TRAIN46'),
        ('rich_3468', 'requests_7309'),
        ('Textualize/rich', 'psf/requests'),
        ('084842abdc20442287e4726e7db7bd109f37a9051b0960e9f299ef4e75aaf947', SELECTION_SHA),
        ('ae15db600976a7999d21653002f338d0761b180c', '7407309c8a8a73aa2f4337184025d440bbedab7a'),
        ('2024-08-26T13:28:30Z', '2026-03-30T15:27:35Z'),
        ("selection['task_number'] == 40", "selection['task_number'] == 46"),
        ('dict(task_number=40,', 'dict(task_number=46,'),
        ('"task_number":40', '"task_number":46'),
        ("({46} if mode == 'reset' else {43})", "({44} if mode == 'reset' else {43})"),
        ("raise TimeoutError('Root-bounded preparation exceeded180s')", "raise TimeoutError('Root-bounded task46 control deadline exceeded')"),
        ('signal.alarm(180)', "signal.alarm(30 if mode == 'reset' else 120)"),
        ('deadline = began+180', "deadline = began+(30 if mode == 'reset' else 110)"),
        ('min(timeout or 45, 45, max(1, deadline-time.monotonic()))', "min(timeout or 45, (30 if mode == 'reset' else 45), max(1, deadline-time.monotonic()))"),
        ('(512*2**20, 512*2**20)', '(2**30, 2**30)'),
        ('disk <= 4*2**30', 'disk <= 2**30'),
        ('worker_seconds=180, command_seconds=45', "worker_seconds=(30 if mode == 'reset' else 120), command_seconds=(30 if mode == 'reset' else 45)"),
    ]
    counts = []
    for before, after in pairs:
        count = code.count(before)
        if not count or after in code:
            raise ValueError('Preparation source seam changed: '+before)
        counts.append(count)
        code = code.replace(before, after)
    inverse = code
    for (before, after), count in reversed(list(zip(pairs, counts))):
        if inverse.count(after) != count:
            raise ValueError('Preparation inverse count changed')
        inverse = inverse.replace(after, before)
    if inverse != original:
        raise ValueError('Whole original preparation inverse failed')
    ast.parse(code)
    return code


def prepare(mode, output):
    module = ModuleType('_frozen_original_task46_preparation')
    module.__file__ = str(Path(__file__).resolve())
    exec(compile(source(), str(SOURCE)+':task46', 'exec'), vars(module))
    return module.prepare(mode, output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--reset', action='store_true')
    modes.add_argument('--grader', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.reset or args.grader:
        if args.output is None:
            raise ValueError('Unique retained output directory required')
        prepare('reset' if args.reset else 'grader', args.output)
    else:
        print('{"default_off":true,"task_number":46,"GPU_Docker_framework_calls":0}')
