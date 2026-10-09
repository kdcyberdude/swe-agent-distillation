"""Original PP1/PP3 service bodies with typed TRAIN epoch source routes."""
import ast
import copy
import hashlib
from pathlib import Path

import grpo31_genuine_service_v2_resume_20261008 as prior

if hashlib.sha256(Path(prior.__file__).read_bytes()).hexdigest() != '55c5b8f98bcbb1252c0ab05288ba2f0859151e994c58083c55490ffdd21cde92':
    raise ValueError('Frozen original dual service recipe changed')

_source_tree = copy.deepcopy(prior._source_tree)
_routes = {'grpo31_genuine_authority_v2_resume_20261008': 'grpo31_base_epoch_remaining_binder_TRAIN_authority_resume_20261008',
    'grpo31_genuine_authority_v2_resume_20261008.py': 'grpo31_base_epoch_remaining_binder_TRAIN_authority_resume_20261008.py',
    'grpo31_genuine_site_v2_resume_20261008': 'grpo31_base_epoch_remaining_binder_TRAIN_site_resume_20261008',
    'grpo31_genuine_service_v2_resume_20261008.py': 'grpo31_base_epoch_remaining_binder_TRAIN_service_resume_20261008.py'}
SEAMS = dict.fromkeys(_routes, 0)
for node in ast.walk(_source_tree):
    if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in _routes:
        SEAMS[node.value] += 1; node.value = _routes[node.value]
if set(SEAMS.values()) != {1}: raise ValueError('Exactly four TRAIN serving source routes required')
exec(compile(ast.fix_missing_locations(_source_tree), __file__, 'exec'), globals())
