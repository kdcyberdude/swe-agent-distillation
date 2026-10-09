"""Original episode and preguard controls; fresh authority and capture route."""
import ast
import copy
import hashlib
from pathlib import Path

import grpo31_genuine_episode_entry_v2_resume_20261008 as prior
PRIOR=Path(prior.__file__)
if hashlib.sha256(PRIOR.read_bytes()).hexdigest()!='184697497df3f8b6bdb8f43a20d9e08c9b7ad2fae273f76f490d86d74300a885':
    raise ValueError('Frozen witnessed episode entry changed')
_tree=copy.deepcopy(prior._tree);SEAMS=dict(authority=0,capture=0)
for node in ast.walk(_tree):
    if isinstance(node,ast.Import):
        for alias in node.names:
            if alias.name=='grpo31_genuine_authority_resume_20261008':alias.name='grpo31_genuine_authority_v2_resume_20261008';SEAMS['authority']+=1
    if isinstance(node,ast.Constant) and node.value=='grpo31_genuine_capture_resume_20261008.py':
        node.value='grpo31_genuine_capture_v2_resume_20261008.py';SEAMS['capture']+=1
if any(value!=1 for value in SEAMS.values()):raise ValueError('Exact unchanged episode namespace routes differ')
exec(compile(ast.fix_missing_locations(_tree),__file__,'exec'),globals())
