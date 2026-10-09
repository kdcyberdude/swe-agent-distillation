"""Fresh exec-affinity route; original objective/math/lease lifetimes retained."""
import ast
import copy
import hashlib
from pathlib import Path
import resource

import grpo31_genuine_supervisor_v2_resume_20261008 as prior

PRIOR=Path(prior.__file__)
if hashlib.sha256(PRIOR.read_bytes()).hexdigest()!='2bd1ba4484a460fd92cd00d286532d8fb0e0ab7a03978fedf3de15808d88b979':
    raise ValueError('Frozen capped supervisor changed')
_tree=copy.deepcopy(prior._tree);SEAMS=dict(preparation=0,admitted_plan=0,entry=0,exec_affinity=0,worker_affinity_witness=0,worker_affinity_gate=0)
for node in ast.walk(_tree):
    if isinstance(node,ast.Constant) and node.value=='grpo31-genuine-episode-resume-20261008-preparation-v2.json':
        node.value='grpo31-genuine-episode-resume-20261008-preparation-v3.json';SEAMS['preparation']+=1
    if isinstance(node,ast.Constant) and node.value=='grpo31-genuine-episode-resume-20261008-admitted-plan-v3.json':
        node.value='grpo31-genuine-episode-resume-20261008-admitted-plan-v4.json';SEAMS['admitted_plan']+=1
    if isinstance(node,ast.Import):
        for name in node.names:
            if name.name=='grpo31_genuine_episode_entry_resume_20261008':name.name='grpo31_genuine_episode_entry_v2_resume_20261008';SEAMS['entry']+=1
    if isinstance(node,ast.FunctionDef) and node.name=='launch_command':
        if not isinstance(node.body[-1],ast.Return):raise ValueError('Exact original launch return boundary')
        node.body[-1:-1]=ast.parse("""
index=argv.index(manifest['command'][0])
argv[index:index]=['/usr/bin/taskset','--cpu-list',','.join(map(str,cpus))]
""").body;SEAMS['exec_affinity']+=1
    if isinstance(node,ast.FunctionDef) and node.name=='runtime_binding':
        for child in ast.walk(node):
            if isinstance(child,ast.Call) and ast.unparse(child.func)=='workers.append':
                child.args[0].keywords.append(ast.keyword(arg='CPU_affinity',value=ast.parse("sorted(os.sched_getaffinity(row['pid']))",mode='eval').body))
                SEAMS['worker_affinity_witness']+=1
            if isinstance(child,ast.Call) and ast.unparse(child.func)=='d.require' and len(child.args)==2 \
                and isinstance(child.args[1],ast.Constant) and child.args[1].value=='Actual resident worker cgroup/epoch required':
                child.args[0]=ast.BoolOp(op=ast.And(),values=[child.args[0],ast.parse(
                    "sorted(os.sched_getaffinity(row['pid']))==d.read(out/'parent_launch_attempt.json')['service_CPUs']",mode='eval').body])
                SEAMS['worker_affinity_gate']+=1
if any(value!=1 for value in SEAMS.values()):raise ValueError('Exact fresh affinity/path seams differ')
exec(compile(ast.fix_missing_locations(_tree),str(PRIOR),'exec'),globals())
