"""CPU-only launch/source identity inverse; reuse paid short fixture/reference/lease proofs."""
import ast
from datetime import datetime,timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
H=Path(__file__).parent
checks=[]
def check(n,v):assert v,n;checks.append(n)
def pin(p):
 r=p.read_bytes();return dict(path=str(p.resolve()),bytes=len(r),sha256=hashlib.sha256(r).hexdigest())
def load(p):
 s=importlib.util.spec_from_file_location('CPU_'+p.stem.replace('-','_'),p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
oldc=H/'baseline32k-D512-online-GQA-prefill-candidate-v1.py';c=H/'baseline32k-D512-online-GQA-prefill-candidate-v2.py';oldw=H/'baseline32k-D512-online-GQA-prefill-operation-worker-v1.py';w=H/'baseline32k-D512-online-GQA-prefill-operation-worker-v2.py';oldp=H/'baseline32k-D512-online-GQA-prefill-operation-controller-v1.py';p=H/'baseline32k-D512-online-GQA-prefill-operation-controller-v2.py'
check('whole_candidate_one_launch_constant_inverse',c.read_text().replace('BM,BN,WARPS,STAGES=16,32,8,1','BM,BN,WARPS,STAGES=16,32,4,1',1)==oldc.read_text())
a,b=load(oldc),load(c);check('kernel_source_byte_identical',a.KERNEL_SOURCE==b.KERNEL_SOURCE);check('actual_warps8_BM16_BN32_stages1',(b.BM,b.BN,b.WARPS,b.STAGES)==(16,32,8,1))
check('whole_worker_source_identity_only_inverse',w.read_text().replace(pin(c)['sha256'],pin(oldc)['sha256'],1)==oldw.read_text())
wm,prior=load(w),load(oldw);check('same_cases_masks_seeds_and_tolerances',wm.CASES==prior.CASES and wm.TOLS==prior.TOLS and all(wm.mask_values(x)==prior.mask_values(x) for x in wm.CASES))
pairs=[("WORKER = HERE/'baseline32k-D512-online-GQA-prefill-operation-worker-v1.py'","WORKER = HERE/'baseline32k-D512-online-GQA-prefill-operation-worker-v2.py'"),("CANDIDATE = HERE/'baseline32k-D512-online-GQA-prefill-candidate-v1.py'","CANDIDATE = HERE/'baseline32k-D512-online-GQA-prefill-candidate-v2.py'")];inverse=p.read_text()
for before,after in reversed(pairs):assert inverse.count(after)==1;inverse=inverse.replace(after,before,1)
check('whole_parent_only_worker_and_candidate_identity_inverse',inverse==oldp.read_text())
check('worker_pinned_candidate_actual_sha',wm.CANDIDATE_SHA==pin(c)['sha256'])
check('bounds_and_result_qualifier_reused',(wm.LIMIT_SECONDS,wm.MAX_GPU_BYTES,wm.MAX_OUTPUT_BYTES)==(120,2*2**30,32*2**20) and ast.dump(next(n for n in ast.parse(w.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='qualify_result'),include_attributes=False)==ast.dump(next(n for n in ast.parse(oldw.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='qualify_result'),include_attributes=False))
readout=H/'baseline32k-D512-online-GQA-prefill-closed-readout-v1.json';r=json.loads(readout.read_text());check('actual_short_v1_closed_pass_sourcebasis',r['actor_closed_passed'] and r['owned_consumer_removed'] and r['source_pins'][0]['sha256']==pin(oldw)['sha256'] and r['source_pins'][1]['sha256']==pin(oldc)['sha256'])
for file in [c,w,p]:
 compile(file.read_text(),str(file),'exec');out=subprocess.run([sys.executable,'-B',str(file)],text=True,capture_output=True,check=True);check('defaultoff_'+file.name,json.loads(out.stdout)['default_off'] is True)
check('no_framework_import','torch' not in sys.modules and 'triton' not in sys.modules)
proof1=H/'baseline32k-D512-online-GQA-prefill-CPUproof-v1.json';parentproof=H/'baseline32k-D512-online-GQA-prefill-operation-controller-CPUproof-v1.json'
check('paid_source_and_parent_proofs_reused',json.loads(proof1.read_text())['passed'] and json.loads(parentproof.read_text())['passed'])
result=dict(schema='baseline32k_D512_online_GQA_prefill_CPUproof_v2',passed=True,CPU_only=True,created_UTC=datetime.now(timezone.utc).isoformat(),checks=checks,check_count=len(checks),candidate_pair=['BM,BN,WARPS,STAGES=16,32,4,1','BM,BN,WARPS,STAGES=16,32,8,1'],controller_pairs=pairs,source_pins=[pin(x) for x in [c,w,p,oldc,oldw,oldp,Path(__file__),proof1,parentproof,readout]],kernel_source_sha256=hashlib.sha256(b.KERNEL_SOURCE.encode()).hexdigest(),scope='Launch-only8warps; finite arithmetic/masks/reference fixtures/math source unchanged. Actual compiler layout/reduction order/numerics/shared/register/spills held; zero spills not correctness prerequisite.')
path=H/'baseline32k-D512-online-GQA-prefill-CPUproof-v2.json';path.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(passed=True,checks=len(checks),receipt=str(path))))
