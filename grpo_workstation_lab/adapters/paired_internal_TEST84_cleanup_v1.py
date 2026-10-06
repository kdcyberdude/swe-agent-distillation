"""Original Docker reconciliation restricted to four manifest-owned TEST paths."""
import ast
import inspect
from pathlib import Path
import re
import textwrap

import real5_cleanup_v1 as original
import paired_internal_TEST84_common_v1 as v

_tree = ast.parse(textwrap.dedent(inspect.getsource(original.AttemptDockerCleanup.__call__)))
_changes = 0
for _node in ast.walk(_tree):
    if isinstance(_node, ast.Constant) and _node.value == r'attempt_\d{2}_seed_\d+':
        _node.value = r'attempt_\d{2}_fastapi_14978_seed_\d+'; _changes += 1
assert _changes == 1
_namespace = dict(original.__dict__)
exec(compile(ast.fix_missing_locations(_tree), __file__, 'exec'), _namespace)
_call = _namespace['__call__']


class AttemptDockerCleanup(original.AttemptDockerCleanup):
    _inventory = v.clone(original.AttemptDockerCleanup._inventory,
        _TASK_NAME=re.compile(r'(?:agent|verify)-\d+-fastapi_14978\Z'))

    def __init__(self, manifest, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.manifest = manifest

    def __call__(self, run_dir):
        v.manifest_gate(self.manifest)
        root = Path(self.manifest['resource_request']['artifact_root'])
        v.require(root.is_relative_to(v.LAB / 'experiments') and root.resolve() == root
            and re.fullmatch(r'PAIRTEST84FINAL[A-Z0-9]{1,32}', root.name),
            'Exact new TEST collector namespace required')
        expected = tuple(root / 'group' / ('attempt_%02d_%s_seed_%d' % (index, instance, seed))
            for index, (_, instance, seed, _) in enumerate(v.expected_order()))
        v.require(tuple(Path(row['output_directory']) for row in self.manifest['episodes']) == expected,
            'Only the four fixed manifest-owned paths admitted')
        run_dir = Path(run_dir)
        v.require(run_dir in expected and run_dir.resolve() == run_dir,
            'No other attempt, directory alias or reused validation path admitted')
        return _call(self, run_dir)
