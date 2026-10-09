"""Source/analytic checks and held packet only; never import a GPU framework."""
import copy
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

from sft31_current_case1_metadata_audit_resume_20261009_v2 import HERE, ROOT, JOB, POLICY, read, require, sha, write
import sft31_current_case1_fp64_gq_resume_20261009_v2 as worker


def analytic_checks():
    import numpy as np
    rng=np.random.default_rng(731203)
    q=rng.normal(size=(3,4));k=rng.normal(size=(5,4));v=rng.normal(size=(5,4));incoming=rng.normal(size=(3,4))
    mask=np.arange(5)[None,:]<=np.array([2,3,4])[:,None]
    def f(x):
        score=(x@k.T);score[~mask]=-np.inf;p=np.exp(score-score.max(axis=-1,keepdims=True));p/=p.sum(axis=-1,keepdims=True)
        return float(np.sum((p@v)*incoming)),p
    _,p=f(q);dp=incoming@v.T;residual=dp-dp[np.arange(3),p.argmax(axis=1)][:,None]
    expected=(p*(residual-np.sum(p*residual,axis=1,keepdims=True)))@k
    checks=[]
    for epsilon in (1e-5,2e-5):
        for row in range(3):
            for dim in range(4):
                a,b=q.copy(),q.copy();a[row,dim]+=epsilon;b[row,dim]-=epsilon
                actual=(f(a)[0]-f(b)[0])/(2*epsilon)
                bound=1e-7+1e-6*abs(expected[row,dim]);error=abs(actual-expected[row,dim])
                require(error<=bound,'Prospective analytical Q VJP finite difference')
                checks.append({'row':row,'feature':dim,'epsilon':epsilon,'absolute_error':float(error),'bound':float(bound)})
    reference=np.ones((1024,512));reference[0]=0
    pass_metrics=worker.metrics(reference.copy(),reference,20)
    require(pass_metrics['coordinate_budget_pass'] and pass_metrics['row_budget_pass'],'Exact represented metric control')
    altered=reference.copy();altered[0,0]=1
    fail_metrics=worker.metrics(altered,reference,20)
    require(not fail_metrics['coordinate_budget_pass'] and not fail_metrics['row_budget_pass']
            and fail_metrics['nonzero_error_on_zero_reference_rows']==1,'Native zero-row failure not waived')
    return checks


def admission_checks(prep):
    plan=copy.deepcopy(prep);review={'path':str(HERE/'synthetic-root-review-v2'),'sha256':'b'*64}
    plan.update(default_off=False,dispatch_allowed=True,root_source_admission=review)
    plan['source_sha256']={**prep['source_sha256'],str(worker.PREP):'a'*64,review['path']:'b'*64}
    original_read,original_sha=worker.read,worker.sha
    def fake_read(path):return prep if Path(path)==worker.PREP else plan
    def fake_sha(path):return {'a':0}.get('unused',plan['source_sha256'][str(path)])
    worker.read=fake_read;worker.sha=fake_sha
    try:
        require(worker.admission(worker.ADMITTED)==plan,'Positive prospective admission contract')
        rejections=[]
        for name,mutate in (
            ('default_off',lambda p:p.update(default_off=True)),
            ('missing_root_overlay',lambda p:p['source_sha256'].pop(review['path'])),
            ('policy_relaxation',lambda p:p['policy'].update(row_rmse_multiplier=.9)),
            ('extra_GPU',lambda p:p['budget'].update(physical_GPU=6)),
            ('new_model_load',lambda p:p['budget'].update(new_model_loads=1)),
            ('extra_key',lambda p:p.update(unreviewed=True))):
            saved=copy.deepcopy(plan);mutate(plan)
            try:worker.admission(worker.ADMITTED)
            except (ValueError,KeyError):rejections.append(name)
            else:raise ValueError('Missing required rejection: '+name)
            plan.clear();plan.update(saved)
        return rejections
    finally:worker.read=original_read;worker.sha=original_sha


def main():
    began=time.monotonic();require(sorted(os.sched_getaffinity(0))==[46],'CPU46 source preparation')
    audit=read(worker.AUDIT);require(audit['status']=='ALL12_ACTUAL_CAPTURE_AND_ARCHIVE_BINDINGS_PASS','Earned actual CPU audit required')
    sources=dict(audit['source_and_evidence_sha256'])
    for path in (Path(__file__).resolve(),HERE/'sft31_current_case1_metadata_audit_resume_20261009_v2.py',
                 HERE/'sft31_current_case1_fp64_gq_resume_20261009_v2.py',worker.AUDIT,
                 HERE/'sft31_sdpa_fp64_reference_v1.py',HERE/'sft31-sdpa-split1-resume-20261008-preparation-v3.json',
                 HERE/'e2b_actor_density_v1.py',HERE.parent/'gpu_queue.py'):
        sources[str(path)]=sha(path)
    prep={'schema':'held_sft31_current_case1_same_input_FP64_gQ_v2','prepared_utc':datetime.now(timezone.utc).isoformat(),
          'default_off':True,'dispatch_allowed':False,'source_sha256':sources,
          'target':{'GPU':0,'UUID':worker.UUID,'capability':[12,0]},'budget':worker.BUDGET,'policy':POLICY,
          'audit':{'path':str(worker.AUDIT),'sha256':sha(worker.AUDIT)},'selected_attention':audit['selected_attention'],
          'policy_origin':{'path':str(HERE/'sft31-sdpa-split1-resume-20261008-preparation-v3.json'),'sha256':sha(HERE/'sft31-sdpa-split1-resume-20261008-preparation-v3.json')},
          'reference_contract':'Same saved represented Q/K/V/incoming/mask. Per-head1024×512 RMS policy; stable FP64 residual-centering plus legacy arithmetic diagnostic. Five GEMMs per assessed head; at most20. Stop after first candidate head coordinate or row failure, native failures separately preserved; later heads explicitly unassessed. No new native replay.',
          'decision':'Determine whether first observed current efficient-SDPA gQ divergence is accuracy-qualified on identical actual operands; do not promote owner/full model/performance.',
          'cost_decision':'At most4heads×5FP64 GEMMs on1024×2048×512 retained tile,180s worker210s queue; no model loading/training. Older T2047/head8:16 reference is incompatible. Hashes alone cannot assess arithmetic accuracy.',
          'root_binding':'Only flags/source map change; add root_source_admission. Source overlay heldprepPIN+reviewPIN; manifest adds admitted planPIN. Protected resource/fixture/policy fields immutable.',
          'training_quality':'UNMEASURED','original_full_gradient_gate':False,'performance_qualified':False,'promotion':False}
    derivatives=analytic_checks();rejections=admission_checks(prep)
    worker_path=HERE/'sft31_current_case1_fp64_gq_resume_20261009_v2.py'
    idle=subprocess.run([sys.executable,str(worker_path)],check=True,capture_output=True,text=True,timeout=10)
    require(json.loads(idle.stdout)=={'default_off':True,'GPU_calls':0,'framework_imports':0},'Actual CLI default-off guard')
    proof={'schema':'sft31_current_case1_FP64_source_proof_v2','status':'SOURCE_ANALYTIC_VJP_AND_DEFAULT_OFF_CONTRACT_PASS',
           'source_sha256':{str(worker_path):sha(worker_path),str(Path(__file__).resolve()):sha(__file__)},
           'derivative_checks':derivatives,'positive_admission_contract':True,'negative_contract_rejections':rejections,
           'native_zero_reference_row_not_waived':True,'actual_default_off_CLI':json.loads(idle.stdout),'framework_imports':0,'GPU_calls':0,
           'wall_seconds':time.monotonic()-began,'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024}
    require(proof['wall_seconds']<=180 and proof['peak_RSS_bytes']<=2**30 and 'torch' not in sys.modules,'Source proof bounded/no framework')
    proof_path=HERE/'sft31-current-case1-FP64-gQ-resume-20261009-source-proof-v2.json';write(proof_path,proof)
    prep['source_sha256'][str(proof_path)]=sha(proof_path);write(worker.PREP,prep)
    manifest={'label':'sft31_current_case1_FP64_gQ_resume_20261009_gpu0_v2','kind':'diagnostic','gpus':[0],
              'command':[str(ROOT/'benchmarks/.venv/bin/python'),str(worker_path),'--run','--plan',str(worker.ADMITTED),'--output','{output}'],
              'cpu_threads':1,'worker_threads':1,'max_ram_gib':16,'max_gpu_memory_mib':{'0':12288},'timeout_seconds':210,
              'default_off':True,'dispatch_allowed':False,'diagnostic_timing':True,'decision':prep['decision'],
              'hold_reason':'Needs root source/resource admission and actual lease; no candidate/full training promotion.',
              'environment':{'CUBLAS_WORKSPACE_CONFIG':':4096:8'},'source_sha256':{**prep['source_sha256'],str(worker.PREP):sha(worker.PREP)}}
    mf=HERE/'sft31-current-case1-FP64-gQ-resume-20261009-manifest-preparation-v2.json';write(mf,manifest)
    large={p:Path(p).stat().st_size for p in sources if Path(p).stat().st_size>64*2**20}
    guide={'preparation':{'path':str(worker.PREP),'sha256':sha(worker.PREP)},'held_manifest':{'path':str(mf),'sha256':sha(mf)},
           'source_proof':{'path':str(proof_path),'sha256':sha(proof_path)},'large_pins':large,
           'root_admission':'Both raw rank4 payloads are99,338,600B. Use bounded streaming manual admission rather than64MiB generic helper. Source exact overlay as worker admission; manifest source closure=admitted plan sources+admittedAPpin. Preserve all fields except flags, hold_reason→null and source closure.',
           'queue_allocation':'GPU0 UUIDc919... only/CPU1/math1/RAM16GiB/GPU12GiB/180s worker210s queue/retained1GiB; root checks actual owners/leases before enqueue.'}
    guide_path=HERE/'sft31-current-case1-FP64-gQ-resume-20261009-root-admission-guide-v2.json';write(guide_path,guide)
    print(json.dumps({'preparation':guide['preparation'],'manifest':guide['held_manifest'],'proof':guide['source_proof'],'large_pins':large,'derivative_checks':len(derivatives),'contract_rejections':rejections}))


if __name__=='__main__':main()
