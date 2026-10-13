"""Bounded CPU-only actual oracle/layout/parent inverse proof; CUDA hidden, no GPU call."""
import ast
from datetime import datetime,timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
from types import SimpleNamespace

H=Path(__file__).parent
WORKER=H/'baseline32k-D512-online-GQA-prefill-long-shape-worker-v1.py'
CONTROLLER=H/'baseline32k-D512-online-GQA-prefill-long-shape-controller-v1.py'
OLD=H/'baseline32k-D512-online-GQA-prefill-operation-controller-v2.py'
OUT=H/'baseline32k-D512-online-GQA-prefill-long-shape-CPUproof-v1.json'
checks=[]
def check(n,v):assert v,n;checks.append(n)
def pin(p):
 raw=p.read_bytes();return dict(path=str(p.resolve()),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
def load(p):
 s=importlib.util.spec_from_file_location('CPU_'+p.stem.replace('-','_'),p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
w=load(WORKER);c=load(CONTROLLER);s=WORKER.read_text();p=CONTROLLER.read_text()
check('source_shape_strides_caps_exact',(w.B,w.H,w.HK,w.Q,w.K,w.D,w.LIMIT_SECONDS,w.MAX_GPU_BYTES,w.MAX_OUTPUT_BYTES)==(2,32,4,31488,32511,512,120,10*2**30,32*2**20))
check('Q_KV_mask_pointer_offset_fit_int32',2*32*31488*512<2**31 and 2*4*32511*512<2**31 and 2*31488*32511<2**31)
check('no_longCPU_payload_copy_or_fullsquareoracle','.cpu()' not in s and 'keys,1024' in s and 'scores=torch.empty((8,len(rows),keys)' in s and "torch.Generator(device='cuda')" in s)
check('nonfinite_selected_LSE_retained_as_JSONnull',"selected_LSE_error if math.isfinite(selected_LSE_error) else None" in WORKER.read_text())
check('same_declared_synthetic_mask_allrows_nonempty',all(w.synthetic_allowed(b,q,0) for b in range(2) for q in range(31488)))
check('causal_offset_hole_tail_semantics',w.synthetic_allowed(0,15,15) and not w.synthetic_allowed(0,15,16) and w.synthetic_allowed(1,15,46) and not w.synthetic_allowed(1,15,47) and not w.synthetic_allowed(1,100,40) and not w.synthetic_allowed(0,31487,31488) and not w.synthetic_allowed(1,31487,31519))
check('short_actualqualification_before_frameworkGPUimport',s.index('basis=json.loads(SHORT_BASIS.read_text())')<s.index('import torch,triton'))
actual=json.loads(c.SHORT_BASIS.read_text());short=load(c.SHORT_WORKER)
check('actual_8warp_short_basis_closed_pass_matching_candidate',actual['closed'] and actual['passed'] and short.qualify_result(actual) and actual['candidate_source_sha256']==w.CANDIDATE_SHA and actual['source_sha256']==w.SHORT_WORKER_SHA)
pairs=json.loads((H/'baseline32k-D512-online-GQA-prefill-long-shape-controller-PREP-v1.json').read_text())['source_pairs'];inverse=p
for before,after in reversed(pairs):check('unique_parent_delta_'+str(pairs.index([before,after])),inverse.count(after)==1);inverse=inverse.replace(after,before,1)
check('whole_controller_inverse_eight_declared_deltas',inverse==OLD.read_text() and len(pairs)==8)
tree=ast.parse(p);run=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='run');assignment=next(n for n in ast.walk(run) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='command' for t in n.targets))
values=dict(owner='CPU_ONLY',uuid=w.UUID,runtime=SimpleNamespace(SNAPSHOT=Path('/READONLY')),durable=Path('/OWNED'),WORKER=c.WORKER,CANDIDATE=c.CANDIDATE,SHORT_WORKER=c.SHORT_WORKER,SHORT_BASIS=c.SHORT_BASIS,IMAGE=c.IMAGE,admission={'expected_sm':'12.0'},os=SimpleNamespace(sched_getaffinity=lambda _: {4,5},getgid=lambda:1000))
argv=eval(compile(ast.Expression(assignment.value),'<actual parent command>','eval'),values)
check('runtime_readonly_and_two_shortbasis_extra_mounts',all(any('target='+target+',readonly' in a for a in argv) for target in ['/env','/input/online-prefill.py','/input/short-worker.py','/input/short-qualification.json']))
check('120worker160parent180q2CPU8host12GiBboard',"queued['max_gpu_memory_mib'] == {'0': 12288}" in p and '120s' in argv and 'time.monotonic()-began < 160' in p and "queued['timeout_seconds'] == 180" in p and argv[argv.index('--memory')+1]=='8g' and argv[argv.index('--cpus')+1]=='2')
check('all_original_OFD_copyruntime_and_ownedcleanup_guards_unchanged','helper.held_fd' in p and p.count('runtime.verify_copy_runtime(admission)')==2 and "actual['Id'] == cid and actual['Config']['Labels']['gemma-swe.unsloth-owner'] == owner" in p)
check('correct_sourcebasis_result_join',"result['short_worker_source_sha256'] == checker.SHORT_WORKER_SHA and result['short_basis_sha256'] == sha(SHORT_BASIS)" in p)
for path in [WORKER,CONTROLLER]:
 compile(path.read_text(),str(path),'exec');done=subprocess.run([sys.executable,'-B',str(path)],text=True,capture_output=True,check=True);check('defaultoff_'+path.name,json.loads(done.stdout)['default_off'] is True)
# Execute the NEW actual selected-row oracle with CPU BF16 tensors and compare
# against independent CPUFP64 grouped dense reference; never invoke CUDA/DSOs.
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
import torch
torch.set_num_threads(1);assert not torch.cuda.is_initialized()
oracles=[]
for B,Q,K in [(1,17,33),(2,17,65)]:
 gen=torch.Generator(device='cpu').manual_seed(20261013+B)
 q=torch.randn((B,Q,32,512),generator=gen).to(torch.bfloat16).permute(0,2,1,3)
 k=torch.randn((B,4,K,512),generator=gen).to(torch.bfloat16);v=torch.randn((B,4,K,512),generator=gen).to(torch.bfloat16)
 mask=torch.tensor([[[[w.synthetic_allowed(b,i,j) for j in range(K)] for i in range(Q)]] for b in range(B)],dtype=torch.bool)
 rows=[0,7,16];y,lse=w.reference_selected(torch,q,k,v,mask,rows)
 cq=q[:,:,rows].double().reshape(B,4,8,len(rows),512);ck=k.double();cv=v.double()
 scores=torch.einsum('bhgrd,bhkd->bhgrk',cq,ck)
 allowed=mask[:,:,rows].expand(B,32,len(rows),K).reshape(B,4,8,len(rows),K);scores=scores.masked_fill(~allowed,float('-inf'))
 reference=torch.einsum('bhgrk,bhkd->bhgrd',scores.softmax(-1),cv).reshape(B,32,len(rows),512)
 lref=torch.logsumexp(scores,-1).reshape(B,32,len(rows));delta=y.double()-reference
 relative=delta.norm().item()/reference.norm().item();maxscaled=delta.abs().max().item()/reference.square().mean().sqrt().item();LSEmax=(lse.double()-lref).abs().max().item()
 check('actual_CPU_oracle_FP64_agreement_'+str(B),relative<=w.TOLS['oracle_FP32_relative_L2_against_CPU_FP64'] and maxscaled<=w.TOLS['oracle_maximum_error_over_CPU_FP64_RMS'] and LSEmax<.005)
 check('query0_singlekey_V_exact_'+str(B),torch.equal(y[0,:,0].to(torch.bfloat16),v[0,:,0].repeat_interleave(8,0)))
 oracles.append(dict(B=B,Q=Q,K=K,rows=rows,relative_L2=relative,maximum_error_over_reference_RMS=maxscaled,LSE_maximum_absolute_error=LSEmax))
check('CPU_oracle_no_CUDA_initialized',not torch.cuda.is_initialized());peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss;check('bounded_CPU_RSS_under2GiB',peak<2*2**20)
r=dict(schema='baseline32k_D512_online_GQA_prefill_long_shape_CPUproof_v1',passed=True,CPU_only=True,created_UTC=datetime.now(timezone.utc).isoformat(),check_count=len(checks),checks=checks,actual_CPU_oracle=oracles,CPU_Torch_version=torch.__version__,CPU_Torch_git_version=torch.version.git_version,CUDA_initialized=False,CPU_threads=1,maximum_RSS_KiB=peak,parent_source_pairs=pairs,source_pins=[pin(x) for x in [WORKER,CONTROLLER,OLD,Path(__file__),c.SHORT_WORKER,c.SHORT_BASIS,c.CANDIDATE]],qualification='CPU oracle/source/layout checks only; longGPUcompile/numerics/memory/model-fit/BW/performance held')
OUT.write_text(json.dumps(r,indent=2,allow_nan=False)+'\n');print(json.dumps(dict(passed=True,checks=len(checks),maxRSSKiB=peak,receipt=str(OUT))))
