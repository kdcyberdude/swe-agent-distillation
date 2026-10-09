"""Same strict native-head verifier on a newly represented raw HTTP request."""
import ast
import copy
import hashlib
from pathlib import Path

import grpo31_actor_gpu5_prefill_readout_resume_20261008 as prior

PRIOR_PATH=Path(prior.__file__)
if hashlib.sha256(PRIOR_PATH.read_bytes()).hexdigest()!='1e076e02d2dc7e9535c652565b769f2cef945a27c0f6ae3a3f9badf43c8fd4ba':
    raise ValueError('Frozen failed strict full-prefill reader changed')
_tree=copy.deepcopy(prior._tree)
REPLACEMENTS={
    'benchmarks/results/training_perf/gpu_queue/jobs/grpo31_actor_gpu5_prefill_phase_resume_20261008_v2':
        'benchmarks/results/training_perf/gpu_queue/jobs/grpo31_prefill_tokenids_phase_resume_20261008_v2',
    'grpo31-actor-gpu5-prefill-resume-20261008-admitted-plan-v2.json':'grpo31-prefill-tokenids-resume-20261008-admitted-plan-v2.json',
}
SEAMS={name:0 for name in REPLACEMENTS};SEAMS['phase_import']=0
for node in ast.walk(_tree):
    if isinstance(node,ast.Constant) and isinstance(node.value,str) and node.value in REPLACEMENTS:
        SEAMS[node.value]+=1;node.value=REPLACEMENTS[node.value]
    if isinstance(node,ast.Import) and len(node.names)==1 and node.names[0].name=='grpo31_actor_gpu5_prefill_phase_resume_20261008':
        node.names[0].name='grpo31_prefill_tokenids_phase_resume_20261008';SEAMS['phase_import']+=1
if any(count!=1 for count in SEAMS.values()):raise ValueError('Exact new raw-request reader routing differs')
exec(compile(ast.fix_missing_locations(_tree),str(PRIOR_PATH),'exec'),globals())
