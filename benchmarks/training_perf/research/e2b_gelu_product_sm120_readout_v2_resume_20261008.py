"""Require the exact SM120a PTX target emitted by the pinned Triton backend."""
import ast
import copy
import hashlib
from pathlib import Path

import e2b_gelu_product_sm120_readout_resume_20261008 as prior

if hashlib.sha256(Path(prior.__file__).read_bytes()).hexdigest() != '94688a7c3ebce933b06f410d9f59c333418f3fe288dafeea7a3354e11b5d6c86':
    raise ValueError('Frozen SM120 readout port changed')
tree = copy.deepcopy(prior.tree); changes = 0
for node in ast.walk(tree):
    if isinstance(node, ast.Constant) and node.value == r'\.target\s+sm_89\b':
        node.value = r'\.target\s+sm_120a\b'; changes += 1
if changes != 1: raise ValueError('Exactly one strict compiled target seam required')
exec(compile(ast.fix_missing_locations(tree), str(Path(prior.__file__)), 'exec'), globals())
