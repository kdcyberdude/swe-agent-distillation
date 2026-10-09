"""Focused manifest correction proof; frozen23+4 semantic/path checks reused."""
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
import grpo31_actor_gpu5_readout_v3_resume_20261008 as r


def main(output):
    began=time.monotonic();checks=[]
    def check(name,value):
        if not value:raise AssertionError(name)
        checks.append(name)
    prior=HERE/'grpo31-actor-gpu5-readout-resume-20261008-cpu-proof-v2.json'
    check('frozen4_path_and23_semantic_checks_reused',
        hashlib.sha256(prior.read_bytes()).hexdigest()=='d884528650e2ca9bcaf6ecc917ecdfc3da3ea7e37bf388b560d04514b4b39e49'
        and r.read(prior)['checks']==4 and r.read(prior)['status']=='PASS'
        and r.read(prior)['reused_CPU_proof']['checks']==23)
    inverse=copy.deepcopy(r._tree)
    class Inverse(ast.NodeTransformer):
        def visit_BoolOp(self,node):
            if ast.unparse(node)==r.NEW_GUARD:
                return ast.copy_location(ast.parse(r.OLD_GUARD,mode='eval').body,node)
            return self.generic_visit(node)
    inverse=Inverse().visit(inverse)
    check('sole_guard_inverse_AST_exact_v2',ast.dump(inverse)==ast.dump(r.prior._tree))
    fn=next(node for node in r._tree.body if isinstance(node,ast.FunctionDef) and node.name=='admit')
    statement=next(node for node in fn.body if isinstance(node,ast.Expr) and isinstance(node.value,ast.Call)
        and len(node.value.args)>1 and isinstance(node.value.args[1],ast.Constant)
        and node.value.args[1].value=='Exact dispatch/pin superset differs')
    expr=compile(ast.fix_missing_locations(ast.Expression(body=copy.deepcopy(statement.value.args[0]))),'<dispatch-guard>','eval')
    prepared={'source_sha256':{'frozen-source':'sha'},'dispatch_admitted':False,'default_off':True,'label':'actor'}
    job=dict(prepared,source_sha256={'frozen-source':'sha','root-source':'rootsha'},dispatch_admitted=True,
        default_off=False,dispatch_allowed=True)
    def accepted(value):return eval(expr,dict(r.__dict__,job=value,prepared_manifest=prepared))
    check('exact_single_dispatch_true_extra_accepted',accepted(job) is True)
    for name,value in [('missing_dispatch', {k:v for k,v in job.items() if k!='dispatch_allowed'}),
        ('false_dispatch',dict(job,dispatch_allowed=False)),('integer_dispatch',dict(job,dispatch_allowed=1)),
        ('unknown_extra',dict(job,unknown_root_field=True)),('missing_protected_key',{k:v for k,v in job.items() if k!='label'}),
        ('dispatch_admission_false',dict(job,dispatch_admitted=False)),('default_off_true',dict(job,default_off=True)),
        ('changed_frozen_source',dict(job,source_sha256={'frozen-source':'wrong'}))]:
        check(name+'_rejected',accepted(value) is False)
    manifest_path=HERE/'grpo31-actor-gpu5-resume-20261008-manifest-v3.json'
    prepared_path=HERE/'grpo31-actor-gpu5-resume-20261008-manifest-preparation-v2.json'
    job_path=r.ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/grpo31_actor_gpu5_phase_resume_20261008_v3/job.json'
    actual_manifest=r.read(manifest_path);actual_job=r.read(job_path);actual_prepared=r.read(prepared_path)
    check('exact_manifest_hash_and_only_approved_actual_metadata_extra',
        hashlib.sha256(manifest_path.read_bytes()).hexdigest()=='7b5d9124cc438291c79a8ab53dddf54e167fcd963681748b37f56d2aeedf8a96'
        and actual_job==actual_manifest and set(actual_job)==set(actual_prepared)|{'dispatch_allowed'}
        and actual_job['dispatch_allowed'] is True)
    check('actual_job_header_passes_exact_changed_guard',eval(expr,dict(r.__dict__,job=actual_job,prepared_manifest=actual_prepared)) is True)
    value={'schema':'grpo31_gpu5_actor_readout_CPU_proof_v3','status':'PASS','checks':len(checks),'passed_checks':checks,
        'wall_seconds':time.monotonic()-began,'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        'CPU_affinity':sorted(os.sched_getaffinity(0)),'GPU_calls':0,'framework_imports':0,'actual_actor_outcome_reads':0,
        'actual_metadata_reads':['GPU manifest-v3','prepared manifest-v2','archived job.json'],
        'reused_CPU_proof':{'path':str(prior),'sha256':hashlib.sha256(prior.read_bytes()).hexdigest(),'checks':4,'prior_semantic_checks':23},
        'coverage_limit':'Focused full changed-guard tests and exact actual source metadata only; no full archive/lifecycle readout rerun and no outcome assessment.'}
    r.core.write(output,value);print(json.dumps({'checks':len(checks),'wall_seconds':value['wall_seconds']}))


if __name__=='__main__':main(Path(sys.argv[1]))
