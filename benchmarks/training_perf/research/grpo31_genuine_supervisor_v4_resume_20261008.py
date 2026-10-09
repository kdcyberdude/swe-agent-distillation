"""Same owned lifetime/affinity supervisor; fresh observer and episode packet."""
import ast
import copy
import hashlib
from pathlib import Path
import resource

import grpo31_genuine_supervisor_v3_resume_20261008 as prior
PRIOR=Path(prior.__file__)
if hashlib.sha256(PRIOR.read_bytes()).hexdigest()!='dd3f34de59302120168ac514c0542efa801ee130f73ac07809d58a0196dab80d':
    raise ValueError('Frozen affinity supervisor changed')
_tree=copy.deepcopy(prior._tree)
REPLACEMENTS={'grpo31-genuine-episode-resume-20261008-preparation-v3.json':'grpo31-genuine-episode-resume-20261008-preparation-v4.json',
    'grpo31-genuine-episode-resume-20261008-admitted-plan-v4.json':'grpo31-genuine-episode-resume-20261008-admitted-plan-v5.json'}
SEAMS={value:0 for value in REPLACEMENTS};SEAMS.update(service=0,entry=0)
for node in ast.walk(_tree):
    if isinstance(node,ast.Constant) and node.value in REPLACEMENTS:
        SEAMS[node.value]+=1;node.value=REPLACEMENTS[node.value]
    if isinstance(node,ast.Import):
        for alias in node.names:
            if alias.name=='grpo31_genuine_service_resume_20261008':alias.name='grpo31_genuine_service_v2_resume_20261008';SEAMS['service']+=1
            elif alias.name=='grpo31_genuine_episode_entry_v2_resume_20261008':alias.name='grpo31_genuine_episode_entry_v3_resume_20261008';SEAMS['entry']+=1
if any(value!=1 for value in SEAMS.values()):raise ValueError('Exact fresh packet routes differ')
exec(compile(ast.fix_missing_locations(_tree),__file__,'exec'),globals())
