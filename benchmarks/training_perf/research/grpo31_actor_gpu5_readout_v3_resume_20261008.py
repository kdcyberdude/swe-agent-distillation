"""Append-only actor manifest correction: one approved dispatch field."""
import ast
import copy
import hashlib
from pathlib import Path

import grpo31_actor_gpu5_readout_v2_resume_20261008 as prior

PRIOR_PATH=Path(__file__).with_name('grpo31_actor_gpu5_readout_v2_resume_20261008.py')
PRIOR_SHA='cc0e4295a40a8087719a67b60882aba18434612e6aa1a720882380623bb8b0f8'
if hashlib.sha256(PRIOR_PATH.read_bytes()).hexdigest()!=PRIOR_SHA:
    raise ValueError('Frozen actor reader v2 changed')
_tree=copy.deepcopy(prior._tree);_changes=0
OLD_GUARD='set(job) == set(prepared_manifest)'
NEW_GUARD="set(job) == set(prepared_manifest) | {'dispatch_allowed'} and job['dispatch_allowed'] is True"

class DispatchField(ast.NodeTransformer):
    def visit_Compare(self,node):
        global _changes
        if ast.unparse(node)==OLD_GUARD:
            _changes+=1
            return ast.copy_location(ast.parse(NEW_GUARD,mode='eval').body,node)
        return self.generic_visit(node)

_tree=DispatchField().visit(_tree)
if _changes!=1:raise ValueError('Exactly one approved dispatch-field guard required')
exec(compile(ast.fix_missing_locations(_tree),str(prior.ORIGINAL_PATH),'exec'),globals())
