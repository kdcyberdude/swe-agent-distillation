"""CPU scalar semantics/source/layout proof; no Torch/Triton or GPU qualification."""
import ast
from datetime import datetime,timezone
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys

H=Path(__file__).parent
CANDIDATE=H/'baseline32k-D512-online-GQA-prefill-candidate-v1.py'
WORKER=H/'baseline32k-D512-online-GQA-prefill-operation-worker-v1.py'
OUT=H/'baseline32k-D512-online-GQA-prefill-CPUproof-v1.json'
checks=[]
def check(name,value):
    assert value,name;checks.append(name)
def reject(name,fn):
    try:fn()
    except AssertionError:check(name,True)
    else:raise AssertionError(name)
def pin(p):
    raw=p.read_bytes();return dict(path=str(p.resolve()),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
def load(p):
    spec=importlib.util.spec_from_file_location('CPU_'+p.stem.replace('-','_'),p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
c=load(CANDIDATE);w=load(WORKER);old=load(H/'baseline32k-large-D512-efficient-attention-operation-worker-v1.py')
check('stdlib_only_module_loading','torch' not in sys.modules and 'triton' not in sys.modules)
for p in [CANDIDATE,WORKER]:
    compile(p.read_text(),str(p),'exec')
    result=subprocess.run([sys.executable,'-B',str(p)],text=True,capture_output=True,check=True)
    check('default_off_'+p.name,json.loads(result.stdout)['default_off'] is True)
k=c.KERNEL_SOURCE;compile(k,'<owned Triton source>','exec')
check('one_private_kernel_two_tensorcore_dot_calls',k.count('@triton.jit')==1 and k.count('tl.dot(')==2 and 'probabilities.to(tl.bfloat16),v,out_dtype=tl.float32' in k)
check('BM16_total_query_rows_one_head_BN32',(c.BM,c.BN,c.WARPS,c.STAGES)==(16,32,4,1) and 'rows=tile*BM+' in k and 'head=tl.program_id(1)' in k and 'group=head//8' in k)
check('FP32_online_scores_denominator_accum_LSE','output=tl.zeros((BM,D),tl.float32)' in k and 'denominator=tl.zeros((BM,),tl.float32)' in k and 'tl.log(' in k and "tl.full((BM,),float('-inf'),tl.float32)" in k)
check('empty_tile_no_nan_and_empty_row_zero_neg_inf',"safe_max=tl.where(next_max==float('-inf'),0.,next_max)" in k and "alpha=tl.where(maximum==float('-inf'),0." in k and 'tl.where(denominator[:,None]>0' in k and "lse=tl.where(denominator>0" in k)
check('explicit_bool_mask_pointer_and_unequal_tail_guards','MS2+keys[None,:]*MS3' in k and '(rows[:,None]<NQ)&(keys[None,:]<NK)' in k and 'keys[:,None]<NK' in k)
check('no_physical_repeat_or_dense_bias_construction','repeat_interleave' not in CANDIDATE.read_text() and 'masked_fill' not in CANDIDATE.read_text() and 'torch.nn' not in CANDIDATE.read_text())
check('actual_shared_is_held_runtime_gate','compiled.metadata.shared<=99*1024' in CANDIDATE.read_text() and 'spill_count=' in CANDIDATE.read_text())
for B,Q,N in [(1,1,129),(1,64,96),(2,16,96),(1,96,96),(1,97,97),(2,17,129)]:
    check('valid_geometry_'+str((B,Q,N)),c.validate_geometry((B,32,Q,512),(B,4,N,512),(B,1,Q,N),1.,(False,False,False))==(B,32,Q,N))
    for heads,T in [(32,Q),(4,N)]:
        token=(T*heads*512,512,heads*512,1);dense=(heads*T*512,T*512,512,1)
        check('token_layout_'+str((B,heads,T)),c.validate_layout((B,heads,T,512),token,0,B*heads*T*512)['family']=='token_major' or T==1)
        check('dense_layout_'+str((B,heads,T)),c.validate_layout((B,heads,T,512),dense,0,B*heads*T*512)['family']=='BHND')
reject('reject_gradient_inputs',lambda:c.validate_geometry((1,32,97,512),(1,4,97,512),(1,1,97,97),1.,(True,False,False)))
reject('reject_HKV16_local_contract',lambda:c.validate_geometry((1,32,97,512),(1,16,97,512),(1,1,97,97),1.,(False,)*3))
reject('reject_wrong_mask_Q',lambda:c.validate_geometry((1,32,97,512),(1,4,97,512),(1,1,96,97),1.,(False,)*3))
reject('reject_scale_change',lambda:c.validate_geometry((1,32,97,512),(1,4,97,512),(1,1,97,97),.5,(False,)*3))
reject('reject_short_backing_storage',lambda:c.validate_layout((2,4,129,512),(129*4*512,512,4*512,1),0,2*4*129*512-1))
reject('reject_broadcast_CPU_relay_layout',lambda:c.validate_layout((2,4,129,512),(0,512,2048,1),0,2*4*129*512))
# Exact retained first-three mask/seed/shape generation routes. Reference arrays
# were not retained: a later GPU screen regenerates source-bound represented inputs.
for i,(case,prior) in enumerate(zip(w.CASES[:3],old.CASES)):
    actual=w.mask_values(case)
    check('retained_mask_'+str(i),actual==[[old.allowed_pairs(prior)] for _ in range(case['B'])])
    check('retained_fixture_parameters_'+str(i),(case['B'],case['Q'],case['K'],case['offset'],case['start'],case['end'],case['seed'])==(prior['batch'],prior['Q'],prior['K'],prior['query_offset'],prior['valid_key_start'],prior['valid_key_end'],20261012+i))
# Source mapping: one query-head CTA directly indexes exactly its native KVhead.
check('all32_heads_map_to_4_KV_groups',[(h//8) for h in range(32)]==[g for g in range(4) for _ in range(8)])
check('last_query_tile_tail_guards',[(q,q<97) for q in range(96,112)]==[(96,True)]+[(q,False) for q in range(97,112)])
# Independent scalar online-softmax identity in Python double, not a GPU
# numerical proxy. The BF16 probability cast remains a distinct GPU error gate.
def online(scores,values,allowed):
    maximum=-math.inf;denominator=0.;acc=0.
    for start in range(0,len(scores),32):
        active=[scores[i] for i in range(start,min(len(scores),start+32)) if allowed[i]]
        nxt=max([maximum]+active);safe=0. if nxt==-math.inf else nxt
        alpha=0. if maximum==-math.inf else math.exp(maximum-safe)
        probabilities=[math.exp(scores[i]-safe) if allowed[i] else 0. for i in range(start,min(len(scores),start+32))]
        acc=acc*alpha+sum(p*values[start+j] for j,p in enumerate(probabilities))
        denominator=denominator*alpha+sum(probabilities);maximum=nxt
    return (acc/denominator,maximum+math.log(denominator)) if denominator else (0.,-math.inf)
scalar_results=[]
for case in w.CASES:
    masks=w.mask_values(case);N=case['K'];scores=[math.sin(i*.13)*23 for i in range(N)];values=[math.cos(i*.37) for i in range(N)]
    for b,heads in enumerate(masks):
        for h in {0,len(heads)-1,min(4,len(heads)-1)}:
            for q in {0,case['Q']//2,case['Q']-1}:
                allowed=heads[h][q];y,lse=online(scores,values,allowed);active=[i for i,a in enumerate(allowed) if a]
                if not active:check('scalar_empty_'+str((case['name'],b,h,q)),y==0. and lse==-math.inf)
                else:
                    maximum=max(scores[i] for i in active);p=[math.exp(scores[i]-maximum) for i in active];total=sum(p)
                    ref=sum(pi*values[i] for pi,i in zip(p,active))/total;lr=maximum+math.log(total)
                    check('scalar_online_'+str((case['name'],b,h,q)),abs(y-ref)<1e-12 and abs(lse-lr)<1e-12)
                scalar_results.append(dict(case=case['name'],batch=b,head=h,query=q,allowed_key_count=len(active),empty=y==0. and not active))
check('no1024_or31K_initial_screen',max(max(x['Q'],x['K']) for x in w.CASES)==129)
check('120s_2GiB_32MiB_operation_bounds',(w.LIMIT_SECONDS,w.MAX_GPU_BYTES,w.MAX_OUTPUT_BYTES)==(120,2*2**30,32*2**20))
check('FW_tolerances_declared_before_assessment',w.TOLS['forward_relative_L2']==.01 and w.TOLS['maximum_absolute_error_over_reference_RMS']==.25 and w.TOLS['LSE_maximum_absolute_error']==.005)
check('no_GPU_FP64_or_backward_source','dtype=torch.float64' not in WORKER.read_text().split('def reference')[1].split('def lse_errors')[0] and '.backward(' not in WORKER.read_text() and "reference(values,mask,torch.float64)" in WORKER.read_text())
check('worker_candidate_source_pin',w.CANDIDATE_SHA==pin(CANDIDATE)['sha256'])
check('reference_arrays_not_invented','metrics-only receipts do not supply reference arrays' in WORKER.read_text())
result=dict(schema='baseline32k_D512_online_GQA_prefill_CPUproof_v1',passed=True,CPU_only=True,created_UTC=datetime.now(timezone.utc).isoformat(),checks=checks,check_count=len(checks),scalar_semantics=scalar_results,source_pins=[pin(p) for p in [CANDIDATE,WORKER,Path(__file__),H/'baseline32k-D512-prefill-megakernel-next-gate-v1.json',H/'baseline32k-large-D512-efficient-attention-operation-worker-v1.py']],kernel_source_sha256=hashlib.sha256(k.encode()).hexdigest(),held=['Actual Triton compile','Actual shared/register/spill resources','BF16P forward errors against represented-input FP32 reference','LSE/tail correctness on actual GPU','Backward/model-fit/training/sustained MFU'],scope='Python exact mask/layout/scalar recurrence/source ABI only; not numerical/GPU qualification')
OUT.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps(dict(passed=True,checks=len(checks),receipt=str(OUT))))
