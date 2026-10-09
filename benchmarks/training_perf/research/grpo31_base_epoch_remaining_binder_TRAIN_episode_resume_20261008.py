"""Original prescribed TRAIN attempt with unchanged grader/controls and cleanup."""
import ast
import copy
import hashlib
from pathlib import Path

import grpo31_base_epoch_group_episode_resume_20261008 as prior
import grpo31_base_epoch_remaining_binder_TRAIN_cleanup_resume_20261008 as cleanup

for module, digest in ((prior, '818d51247569b0669e5e086aafff6df223b0b4f90c75311d8df906486a41db1c'),
    (cleanup, '07858706af3974c860c674925cd274925089a4429a939a8cb99f7ec2f0b2c287')):
    if hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest() != digest:
        raise ValueError('Frozen original episode or qualified task6 cleanup changed')


def fixed_group_namespace(original, common):
    namespace = prior.fixed_group_namespace(original, common)
    namespace['AttemptDockerCleanup'] = cleanup.prepared_cleanup()
    return namespace


_tree = copy.deepcopy(prior._tree)
SEAMS = {'authority': 0, 'capture': 0, 'index': 0}
for node in ast.walk(_tree):
    if isinstance(node, ast.Import):
        for alias in node.names:
            if alias.name == 'grpo31_genuine_authority_v2_resume_20261008':
                alias.name = 'grpo31_base_epoch_remaining_binder_TRAIN_authority_resume_20261008'; SEAMS['authority'] += 1
    if isinstance(node, ast.Constant) and node.value == 'grpo31_genuine_capture_v2_resume_20261008.py':
        node.value = 'grpo31_base_epoch_remaining_binder_TRAIN_capture_resume_20261008.py'; SEAMS['capture'] += 1
    if isinstance(node, ast.Compare) and ast.unparse(node) == "args.index == manifest['bounded_attempt_index'] == 1":
        replacement = ast.parse("args.index == manifest['bounded_attempt_index'] and 0 <= args.index < 6", mode='eval').body
        node.__class__ = ast.BoolOp; node.__dict__.clear(); node.__dict__.update(replacement.__dict__); SEAMS['index'] += 1
if set(SEAMS.values()) != {1}: raise ValueError('Exactly three prescribed TRAIN episode routes required')
exec(compile(ast.fix_missing_locations(_tree), __file__, 'exec'), globals())
