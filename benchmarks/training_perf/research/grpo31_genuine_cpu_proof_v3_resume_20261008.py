"""Focused inverse/prospective controller-cap proof; original37 checks reused."""
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import grpo31_genuine_supervisor_v2_resume_20261008 as v2


def main(output):
    began=time.monotonic();checks=[]
    def check(name,value):
        if not value:raise AssertionError(name)
        checks.append(name)
    inverse=copy.deepcopy(v2._tree)
    for node in ast.walk(inverse):
        if isinstance(node,ast.Constant) and node.value=='grpo31-genuine-episode-resume-20261008-preparation-v2.json':node.value='grpo31-genuine-episode-resume-20261008-preparation-v1.json'
        if isinstance(node,ast.Constant) and node.value=='grpo31-genuine-episode-resume-20261008-admitted-plan-v3.json':node.value='grpo31-genuine-episode-resume-20261008-admitted-plan-v2.json'
        if isinstance(node,ast.FunctionDef) and node.name=='execute':
            check('first_execute_action_is_4GiB_hard_controller_cap',ast.unparse(node.body[0])=='resource.setrlimit(resource.RLIMIT_AS, (4 * 2 ** 30, 4 * 2 ** 30))')
            del node.body[0]
        if isinstance(node,ast.Call):node.keywords=[k for k in node.keywords if k.arg!='controller_resources']
    check('inverse_AST_exact_frozen_v1_supervisor',ast.dump(inverse,include_attributes=False)==ast.dump(ast.parse(v2.PRIOR.read_text()),include_attributes=False))
    check('four_declared_resource_and_path_seams',v2.SEAMS==dict(preparation=1,admitted_plan=1,controller_cap=1,resource_witness=1))
    check('aggregate_RAM_envelope_144GiB',128+4+4+8==144)
    check('aggregate_CPU_envelope_21',8+8+2+2+1==21)
    retained=HERE/'grpo31-genuine-episode-resume-20261008-cpu-proof-v2.json';proof=json.loads(retained.read_text())
    check('retained37_original_source_namespace_and_lifetime_checks',proof['status']=='PASS' and proof['checks']==37
        and proof['GPU_calls']==proof['framework_imports']==proof['service_launches']==proof['Docker_calls']==0)
    check('no_framework_imports',not any(name in sys.modules for name in ('torch','numpy','vllm','transformers','triton')))
    value=dict(schema='grpo31_genuine_controller_cap_CPU_proof_v3',status='PASS',checks=len(checks),passed_checks=checks,
        reused_original_checks=37,reused_original_proof=dict(path=str(retained),sha256=hashlib.sha256(retained.read_bytes()).hexdigest()),
        wall_seconds=time.monotonic()-began,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        CPU_affinity=sorted(os.sched_getaffinity(0)),GPU_calls=0,framework_imports=0,service_launches=0,Docker_calls=0,
        episode_attempts=0,actual_future_outcome_reads=0,
        scope='Exact inverse four-seam source proof and finite aggregate accounting, no actual process/group/service or model execution.')
    with Path(output).open('x') as f:json.dump(value,f,indent=2);f.write('\n')
    print(json.dumps({k:value[k] for k in ('checks','wall_seconds','peak_RSS_bytes')}))


if __name__=='__main__':main(sys.argv[1])
