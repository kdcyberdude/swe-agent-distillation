"""Sole queue-path correction proof; frozen23 semantic checks reused."""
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
import grpo31_actor_gpu5_readout_v2_resume_20261008 as r


def main(output):
    began=time.monotonic();checks=[]
    def check(name,value):
        if not value:raise AssertionError(name)
        checks.append(name)
    prior=HERE/'grpo31-actor-gpu5-readout-resume-20261008-cpu-proof-v1.json'
    check('frozen23_semantic_scope_density_tests_reused',hashlib.sha256(prior.read_bytes()).hexdigest()=='e917983eb48bb2b48ccd5e2b16be282dcc1bf378b7b780b0c6a313da8df34daa'
        and r.read(prior)['checks']==23 and r.read(prior)['status']=='PASS')
    inverse=copy.deepcopy(r._tree)
    for node in ast.walk(inverse):
        if isinstance(node,ast.Constant) and node.value==r.NEW:node.value=r.OLD
    check('sole_path_inverse_AST_exact',ast.dump(inverse)==ast.dump(ast.parse(r.ORIGINAL_PATH.read_text())))
    fn=next(node for node in r._tree.body if isinstance(node,ast.FunctionDef) and node.name=='admit')
    expr=ast.Expression(body=copy.deepcopy(fn.body[0].value.args[0]))
    check('actual_results_queue_root_accepted',eval(compile(ast.fix_missing_locations(expr),'<exact-job-root>','eval'),
        dict(r.__dict__,jobpath=r.ROOT/r.NEW)) is True)
    check('wrong_source_tree_queue_root_rejected',eval(compile(ast.fix_missing_locations(expr),'<exact-job-root>','eval'),
        dict(r.__dict__,jobpath=r.ROOT/r.OLD)) is False)
    value={'schema':'grpo31_gpu5_actor_readout_CPU_proof_v2','status':'PASS','checks':len(checks),'passed_checks':checks,
        'wall_seconds':time.monotonic()-began,'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        'CPU_affinity':sorted(os.sched_getaffinity(0)),'GPU_calls':0,'framework_imports':0,'actual_future_payload_reads':0,
        'reused_CPU_proof':{'path':str(prior),'sha256':hashlib.sha256(prior.read_bytes()).hexdigest(),'checks':23}}
    r.core.write(output,value);print(json.dumps({'checks':len(checks),'wall_seconds':value['wall_seconds']}))


if __name__=='__main__':main(Path(sys.argv[1]))
