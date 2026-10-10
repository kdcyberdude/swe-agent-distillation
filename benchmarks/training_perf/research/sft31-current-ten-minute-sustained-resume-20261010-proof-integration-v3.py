"""Minimal canonical-peak/namespace regression; frozen75 V2 checks reused."""
import ast
from datetime import datetime,timedelta,timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import resource
import signal
import sys
import time
H=Path(__file__).resolve().parent;P='sft31-current-ten-minute-sustained-resume-20261010-'
CHECKS={}
def check(ok,name):
    if not ok:raise AssertionError(name)
    CHECKS[name]=True

def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def main():
    began=time.monotonic();signal.alarm(85);resource.setrlimit(resource.RLIMIT_AS,(512*2**20,512*2**20))
    check(os.sched_getaffinity(0)=={46} and os.environ.get('CUDA_VISIBLE_DEVICES')=='' and all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')),'CPU46_CVDempty_math1_AS512')
    sys.path.insert(0,str(H));w=load(H/(P+'worker-v3.py'),'actual_sustained_V3');c=load(H/(P+'controller-v3.py'),'actual_sustained_controller_V3')
    old=(H/(P+'worker-v2.py')).read_text();new=(H/(P+'worker-v3.py')).read_text();inverse=new
    seams=(('preparation-{mode}-v2.json','preparation-{mode}-v3.json'),('admitted-plan-{mode}-v2.json','admitted-plan-{mode}-v3.json'),('nominal_flops == 1124.1 * 10**12','nominal_flops == 1124100000000000'))
    for before,after in reversed(seams):check(inverse.count(after)==1,'Unique_exact_V3_worker_seam_'+before);inverse=inverse.replace(after,before,1)
    check(inverse==old,'Whole_worker_inverse_2namespace_1exact_peak_guard')
    oldc=(H/(P+'controller-v2.py')).read_text();newc=(H/(P+'controller-v3.py')).read_text()
    check(newc.count('worker-v3.py')==2 and newc.replace('worker-v3.py','worker-v2.py')==oldc,'Whole_controller_2worker_namespace_inverse')
    prior=json.loads((H/(P+'proof-integration-v2.json')).read_text());check(prior['passed'] and prior['checks']==75,'Frozen75_V2_real_scope_accounting_cleanup_proofs_reused')
    peak=sum((209.5 if name=='5090' else 165.2)*1e12 for name in ('5090','5090','4090','4090','4090','5090'))
    check(peak==1124100000000000 and 1124.1*10**12!=peak and peak-1124.1*10**12==math.ulp(peak),'REAL_production_6card_sum_one_ULP_literal_reproduction')
    for mode in ('integration','sustained'):
        plan=json.loads((H/(P+f'preparation-{mode}-v3.json')).read_text());runtime=w.Runtime(plan);N=6 if mode=='integration' else 15
        runtime.rank=0;runtime.completed_updates=N;runtime.start_ns=10**12;runtime.done=True
        runtime.start_boundary={'root_monotonic_ns':runtime.start_ns};seconds=120 if mode=='integration' else 615
        runtime.end_boundary={'local_post_control_monotonic_ns':runtime.start_ns+seconds*10**9};runtime.control_broadcasts=N+1
        class Power:
            def interval(self,start,end):return {'seconds':(end-start)/1e9,'joules':None,'scope':'scalar_simulation_not_measurement'}
        runtime.power=Power();rows=[]
        for i in range(N):
            batch=runtime.batches[i%6]
            rows.append({'optimizer_step':i+1,'repetition':i+1,'batch_index':i%6,'batch_sha256':batch['sha256'],
              'global_input_tokens':batch['global_input_tokens'],'global_target_tokens':batch['global_target_tokens'],
              'useful_model_training_flops_estimate':10**12,'root_complete_seconds':(i+1)*(20 if mode=='integration' else 41),
              'started_utc':(datetime(2026,10,10,tzinfo=timezone.utc)+timedelta(seconds=41*i)).isoformat(),
              'ended_utc':(datetime(2026,10,10,tzinfo=timezone.utc)+timedelta(seconds=41*i+1)).isoformat()})
        gathered=[{'rows':[{}]+rows,'sustained':runtime.report()} for _ in range(6)];result={'measured_loop':{}}
        runtime.account(gathered,result,peak)
        check(result['measured_loop']['estimated_mfu_pct_of_nominal_dense_bf16']==100*N*6*10**12/seconds/1124100000000000
              and result['sustained_MFU_qualified'] is False,mode+'_REAL_V3_accounting_accepts_production_sum_canonical_physics_denominator')
        try:runtime.account(gathered,result,1124100000000001)
        except ValueError:check(True,mode+'_wrong_physical_peak_rejected_without_tolerance_relaxation')
        else:raise AssertionError('Wrong peak accepted')
        check(w.PREPS[mode].name.endswith(f'preparation-{mode}-v3.json') and w.APS[mode].name.endswith(f'admitted-plan-{mode}-v3.json')
             and 'worker-v3.py' in c.controller_source(plan),mode+'_actual_new_paths_controller_namespace')
    selected=Path(plan['selected_worker_snapshot']).read_text();rendered=w.training_source(selected,'candidate')
    check(hashlib.sha256(rendered.encode()).hexdigest()==prior['rendered_training_source_sha256'],'Rendered_c1f_training_math_and_hooks_byte_exact_unchanged')
    check(not any(n=='torch' or n.startswith(('torch.','triton','numpy','transformers','safetensors')) for n in sys.modules),'No_framework_or_GPU_imports')
    result={'schema':'sft31_sustained_executable_source_integration_proof_v3','passed':True,'source_only':True,'checks':len(CHECKS),'gates':CHECKS,
      'reused_checks':75,'reused_proof':{'path':str(H/(P+'proof-integration-v2.json')),'bytes':(H/(P+'proof-integration-v2.json')).stat().st_size,'sha256':hashlib.sha256((H/(P+'proof-integration-v2.json')).read_bytes()).hexdigest()},
      'production_card_sum':peak,'incorrect_literal':1124.1*10**12,'literal_difference_ULPs':1,'canonical_nominal_flops':1124100000000000,
      'rendered_training_source_sha256':hashlib.sha256(rendered.encode()).hexdigest(),'elapsed_seconds':time.monotonic()-began,'actual_admission_executed':False,
      'framework_imports':0,'GPU_calls':0,'tensor_payload_reads':0,'qualification':prior['qualification']}
    (H/(P+'proof-integration-v3.json')).write_text(json.dumps(result,indent=2,sort_keys=True)+'\n');print(json.dumps({'passed':True,'checks':len(CHECKS),'seconds':result['elapsed_seconds']}));signal.alarm(0)
if __name__=='__main__':main()
