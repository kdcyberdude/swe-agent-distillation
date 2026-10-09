"""Strict unchanged all-row/native episode reader; fresh inspection-safe worker."""
import ast
import copy
import hashlib
from pathlib import Path

import grpo31_genuine_readout_v3_resume_20261008 as prior
PRIOR=Path(prior.__file__)
if hashlib.sha256(PRIOR.read_bytes()).hexdigest()!='0de3c077d545301e250ab77657b633298d603d9d35da45cc85da28ab7c6526d0':
    raise ValueError('Frozen every-row genuine reader changed')
service_affinity_gate=prior.service_affinity_gate
episode_affinity_gate=prior.episode_affinity_gate
numeric_episode_gate=prior.numeric_episode_gate
_tree=copy.deepcopy(prior._tree)
REPLACEMENTS={
    'benchmarks/results/training_perf/gpu_queue/jobs/grpo31_genuine_one_episode_resume_20261008_v5':'benchmarks/results/training_perf/gpu_queue/jobs/grpo31_genuine_one_episode_resume_20261008_v6',
    'grpo31-genuine-episode-resume-20261008-admitted-plan-v5.json':'grpo31-genuine-episode-resume-20261008-admitted-plan-v6.json',
    'grpo31-genuine-episode-resume-20261008-preparation-v4.json':'grpo31-genuine-episode-resume-20261008-preparation-v5.json',
    'grpo31-genuine-episode-resume-20261008-manifest-preparation-v4.json':'grpo31-genuine-episode-resume-20261008-manifest-preparation-v5.json',
    'grpo31-genuine-episode-resume-20261008-readout-preparation-v3.json':'grpo31-genuine-episode-resume-20261008-readout-preparation-v4.json',
    'grpo31-genuine-episode-resume-20261008-readout-admitted-plan-v4.json':'grpo31-genuine-episode-resume-20261008-readout-admitted-plan-v5.json',
    'grpo31_genuine_supervisor_v4_resume_20261008.py':'grpo31_genuine_supervisor_v5_resume_20261008.py'}
SEAMS={value:0 for value in REPLACEMENTS}
for node in ast.walk(_tree):
    if isinstance(node,ast.Constant) and isinstance(node.value,str) and node.value in REPLACEMENTS:
        SEAMS[node.value]+=1;node.value=REPLACEMENTS[node.value]
if any(value!=1 for value in SEAMS.values()):raise ValueError('Exact inspection-safe fresh reader routes differ')
exec(compile(ast.fix_missing_locations(_tree),__file__,'exec'),globals())
