"""Original attempts2..5; only prospective index routing differs from seed1."""
import ast
import copy
import hashlib
from pathlib import Path

import grpo31_base_epoch_group_episode_resume_20261008 as prior

SOURCE = Path(prior.__file__).resolve()
SOURCE_SHA = '818d51247569b0669e5e086aafff6df223b0b4f90c75311d8df906486a41db1c'
if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != SOURCE_SHA:
    raise ValueError('Frozen seed1 original episode facade changed')
fixed_group_namespace = prior.fixed_group_namespace
repaired_validator_tree = prior.repaired_validator_tree

_tree = copy.deepcopy(prior._tree)
SEAMS = 0
for node in ast.walk(_tree):
    if isinstance(node, ast.Compare) and ast.unparse(node) == "args.index == manifest['bounded_attempt_index'] == 1":
        replacement = ast.parse("args.index == manifest['bounded_attempt_index'] and args.index in (2, 3, 4, 5)", mode='eval').body
        node.__class__ = ast.BoolOp
        node.__dict__.clear()
        node.__dict__.update(replacement.__dict__)
        SEAMS += 1
if SEAMS != 1:
    raise ValueError('Exactly one next original attempt index routing seam required')
exec(compile(ast.fix_missing_locations(_tree), __file__, 'exec'), globals())
