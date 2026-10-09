"""Unchanged numeric observer with an explicit six-attempt epoch ceiling."""
import ast
import copy
import hashlib
from pathlib import Path

import grpo31_genuine_numeric_resume_20261008 as prior

PRIOR_SHA = '51e5acf7c086db1cdd36a2319730bf292226dc4219c3dca9a85df23d71894949'
if hashlib.sha256(Path(prior.__file__).read_bytes()).hexdigest() != PRIOR_SHA:
    raise ValueError('Frozen original numeric observer changed')
RECORD_LIMIT = 6 * prior.RECORD_LIMIT
BYTE_LIMIT = 6 * prior.BYTE_LIMIT
ADAPTERS = prior.ADAPTERS
_tree = copy.deepcopy(prior._tree)
_seams = 0
for node in ast.walk(_tree):
    if isinstance(node, ast.Compare) and ast.unparse(node) == '_sequence >= 131072':
        node.comparators[0].value = RECORD_LIMIT; _seams += 1
if _seams != 1: raise ValueError('Exactly one cumulative numeric row ceiling seam required')
exec(compile(ast.fix_missing_locations(_tree), __file__, 'exec'), globals())
ROOT = prior.ROOT
GPU = None
