"""Evaluation-only cleanup for the eight immutable original attempt paths."""
import ast
import hashlib
import inspect
import json
from pathlib import Path
import re
import textwrap
from types import FunctionType
import real5_cleanup_v1 as original

LAB = Path(__file__).resolve().parents[1]
OLD_MANIFEST = LAB / 'experiments/PAIRINTERNALFINALBOOT3A/manifest.json'
OLD_SHA = '9da55d86182b684aaa37b85b48eaee49bfe0767d87209856a070bf922c07a678'


def exact_paths():
    if hashlib.sha256(OLD_MANIFEST.read_bytes()).hexdigest() != OLD_SHA:
        raise ValueError('Exact original paired manifest required')
    rows = json.loads(OLD_MANIFEST.read_text())['episodes']
    expected = [LAB / 'experiments/PAIRINTERNALFINALBOOT3A/group' /
        ('attempt_%02d_%s_seed_%d' % (i, row['instance_id'], row['seed'])) for i, row in enumerate(rows)]
    if len(rows) != 8 or any(row['attempt_index'] != i or row['instance_id'] not in
        ('fastapi_14360', 'rich_3471') or Path(row['output_directory']) != expected[i]
        for i, row in enumerate(rows)):
        raise ValueError('Exact original eight task-qualified paths required')
    return tuple(expected)


_tree = ast.parse(textwrap.dedent(inspect.getsource(original.AttemptDockerCleanup.__call__)))
_changes = 0
for node in ast.walk(_tree):
    if isinstance(node, ast.Constant) and node.value == r'attempt_\d{2}_seed_\d+':
        node.value = r'attempt_\d{2}_(?:fastapi_14360|rich_3471)_seed_\d+'; _changes += 1
assert _changes == 1
_namespace = dict(original.__dict__)
exec(compile(ast.fix_missing_locations(_tree), __file__, 'exec'), _namespace)
_call = _namespace['__call__']
_inventory = FunctionType(original.AttemptDockerCleanup._inventory.__code__,
    {**original.__dict__, '_TASK_NAME': re.compile(r'(?:agent|verify)-\d+-(?:fastapi_14360|rich_3471)\Z')})


class AttemptDockerCleanup(original.AttemptDockerCleanup):
    _inventory = _inventory

    def __call__(self, run_dir):
        run_dir = Path(run_dir)
        if run_dir not in exact_paths() or run_dir.resolve() != run_dir:
            raise ValueError('Only exact original eight evaluation paths; no aliases')
        return _call(self, run_dir)
