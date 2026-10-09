"""Same original supervisor; explicit4GiB controller cap completes144GiB envelope."""
import ast
import copy
import hashlib
from pathlib import Path
import resource

import grpo31_genuine_supervisor_resume_20261008 as prior

PRIOR=Path(prior.__file__)
if hashlib.sha256(PRIOR.read_bytes()).hexdigest()!='382f81f2253657e8302b27f9dc140f92e6eff380f7dbb1dbc8a8e2b877ccecba':
    raise ValueError('Frozen genuine supervisor source changed')
_tree=ast.parse(PRIOR.read_text());SEAMS=dict(preparation=0,admitted_plan=0,controller_cap=0,resource_witness=0)
for node in ast.walk(_tree):
    if isinstance(node,ast.Constant) and node.value=='grpo31-genuine-episode-resume-20261008-preparation-v1.json':
        node.value='grpo31-genuine-episode-resume-20261008-preparation-v2.json';SEAMS['preparation']+=1
    if isinstance(node,ast.Constant) and node.value=='grpo31-genuine-episode-resume-20261008-admitted-plan-v2.json':
        node.value='grpo31-genuine-episode-resume-20261008-admitted-plan-v3.json';SEAMS['admitted_plan']+=1
    if isinstance(node,ast.FunctionDef) and node.name=='execute':
        node.body[:0]=ast.parse('resource.setrlimit(resource.RLIMIT_AS,(4*2**30,4*2**30))').body;SEAMS['controller_cap']+=1
    if isinstance(node,ast.Call) and ast.unparse(node.func)=='dict' and any(k.arg=='schema' and isinstance(k.value,ast.Constant)
        and k.value.value=='grpo31_genuine_one_episode_phase_v1' for k in node.keywords):
        node.keywords.append(ast.keyword(arg='controller_resources',value=ast.parse(
            'dict(address_space_limit_bytes=resource.getrlimit(resource.RLIMIT_AS)[0],'
            'peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'
            'CPU_affinity=sorted(os.sched_getaffinity(0)),service_host_RAM_GiB=128,episode_host_RAM_GiB=4,Docker_host_RAM_GiB=8)',mode='eval').body))
        SEAMS['resource_witness']+=1
if any(value!=1 for value in SEAMS.values()):raise ValueError('Exact controller resource/path seams differ')
exec(compile(ast.fix_missing_locations(_tree),str(PRIOR),'exec'),globals())
