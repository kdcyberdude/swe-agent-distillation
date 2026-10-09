"""Two-predicate case-only source inverse and read-only missing-Docker proof."""
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
from types import SimpleNamespace
import uuid

HERE=Path(__file__).resolve().parent
OLD=HERE/'e2b_graph_patch_collection_regrade_resume_20261008.py'
NEW=HERE/'e2b_graph_patch_collection_regrade_v2_resume_20261008.py'

def sha(p):return hashlib.file_digest(Path(p).open('rb'),'sha256').hexdigest()

def run():
    began=time.monotonic();assert len(os.sched_getaffinity(0))==1
    checks=[]
    def check(name,ok):
        assert ok,name;checks.append({'name':name,'passed':True})
    old=OLD.read_text();new=NEW.read_text();inverse=new
    changes=[("'No such object' in inspection.stderr or 'No such container' in inspection.stderr","'no such object' in inspection.stderr.lower() or 'no such container' in inspection.stderr.lower()"),("'No such object' in closed.stderr or 'No such container' in closed.stderr","'no such object' in closed.stderr.lower() or 'no such container' in closed.stderr.lower()")]
    for original,replacement in changes:
        check('unique source seam '+original.split(' in ')[1].split('.')[0],inverse.count(replacement)==1)
        inverse=inverse.replace(replacement,original)
    check('complete source inverse byte-exact oldworker',inverse==old)
    check('complete AST inverse exact oldworker',ast.dump(ast.parse(inverse),include_attributes=False)==ast.dump(ast.parse(old),include_attributes=False))
    spec=importlib.util.spec_from_file_location('regrade_case_v2',NEW);w=importlib.util.module_from_spec(spec);spec.loader.exec_module(w)
    check('all resource constants unchanged',w.POLICY=={'task_id':'fastapi_14301','attempt_index':4,'seed':731735,'CPU_threads':1,'Docker_CPU_threads':1,'host_RAM_GiB':8,'Docker_RAM_GiB':7,'work_seconds':130,'cleanup_seconds':20,'worker_seconds':150,'external_seconds':180,'new_rollouts':0,'new_GPU_or_HTTP_or_optimizer_calls':0})
    compiled=[compile(expression,'missing-container-predicate','eval') for _,expression in changes]
    def accepted(text):return all(eval(c,{'inspection':SimpleNamespace(stderr=text),'closed':SimpleNamespace(stderr=text)}, {}) for c in compiled)
    for text in ('Error: No such object: owned','error: no such object: owned','Error response from daemon: No such container: owned','ERROR: NO SUCH CONTAINER: OWNED'):
        check('missing identity accepted '+text,accepted(text))
    for text in ('permission denied connecting Docker socket','Cannot connect to the Docker daemon','network connection refused','Error response from daemon: internal server error','no such image: other','invalid bind mount specification'):
        check('other error rejected '+text,not accepted(text))
    name='e2b-missing-proof-'+uuid.uuid4().hex
    actual=subprocess.run(['docker','inspect',name],capture_output=True,text=True,timeout=3,check=False)
    check('actual nonce inspection missing only',actual.returncode==1 and json.loads(actual.stdout)==[] and accepted(actual.stderr))
    check('retained exact old predicate rejects actual lowercase form',not any(eval(compile(original,'old-missing-predicate','eval'),{'inspection':SimpleNamespace(stderr=actual.stderr),'closed':SimpleNamespace(stderr=actual.stderr)}, {}) for original,_ in changes))
    proc=subprocess.run([sys.executable,str(NEW)],capture_output=True,text=True,timeout=5,check=True,env={**os.environ,'CUDA_VISIBLE_DEVICES':''})
    check('newentry defaultoff',json.loads(proc.stdout)=={'dispatch_allowed':False,'GPU_HTTP_Docker_framework_calls':0})
    return {'schema':'e2b_patch_collection_regrade_missing_container_CPU_proof_v1','status':'PASS','old_worker_sha256':sha(OLD),'new_worker_sha256':sha(NEW),'proof_source_sha256':sha(__file__),'checks_count':len(checks),'checks':checks,'actual_read_only_Docker_inspection':{'argv':['docker','inspect',name],'exit_code':actual.returncode,'stdout':actual.stdout,'stderr':actual.stderr,'container_created':False},'previous45source_checks_reused_not_repeated':True,'CPU_affinity':sorted(os.sched_getaffinity(0)),'wall_seconds':time.monotonic()-began,'maximum_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'GPU_HTTP_Docker_create_framework_or_new_reward_calls':0,'qualification':'Only current CLI missing-container case normalization; no broader errors/old failure/math change.'}

if __name__=='__main__':print(json.dumps(run(),indent=2,sort_keys=True))
