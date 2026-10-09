"""Default-off same represented-input gQ reference; no native/model replay."""
import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import resource
import signal
import sys
import time

from sft31_current_case1_metadata_audit_resume_20261009_v2 import HERE, ROOT, JOB, POLICY, array, audit, read, require, sha, write

PREP = HERE/'sft31-current-case1-FP64-gQ-resume-20261009-preparation-v2.json'
ADMITTED = HERE/'sft31-current-case1-FP64-gQ-resume-20261009-admitted-plan-v2.json'
AUDIT = HERE/'sft31-current-case1-metadata-audit-resume-20261009-result-v2.json'
UUID = 'GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4'
BUDGET = {'physical_GPU':0,'CPU_threads':1,'math_threads':1,'host_RAM_GiB':16,
          'GPU_NVML_increment_MiB':12288,'Torch_allocator_GiB':10,'worker_seconds':180,'queue_seconds':210,
          'retained_output_bytes':2**30,'new_model_loads':0,'new_SDPA_calls':0,'new_training_calls':0}


def admission(path):
    require(Path(path).resolve()==ADMITTED, 'Exact root-admitted plan')
    prep,plan=read(PREP),read(path)
    require(set(plan)==set(prep)|{'root_source_admission'} and prep['default_off'] is True and prep['dispatch_allowed'] is False
            and plan['default_off'] is False and plan['dispatch_allowed'] is True,'Exact default-off root admission')
    require(all(plan[k]==v for k,v in prep.items() if k not in ('default_off','dispatch_allowed','source_sha256')), 'Protected mathematical/fixture/resource contract')
    root=plan['root_source_admission']
    require(plan['source_sha256']=={**prep['source_sha256'],str(PREP):sha(PREP),root['path']:root['sha256']},'Exact root source overlay')
    require(plan['budget']==BUDGET and plan['policy']==POLICY and plan['target']=={'GPU':0,'UUID':UUID,'capability':[12,0]},'Exact target and original policy')
    for name,digest in plan['source_sha256'].items():
        require(sha(name)==digest,'Frozen source/actual retained operand changed: '+name)
    return plan


def metrics(actual,reference,head):
    import numpy as np
    require(actual.shape==reference.shape==(1024,512) and np.isfinite(actual).all() and np.isfinite(reference).all(), 'Full-head finite native/reference')
    delta=np.abs(actual-reference);rms=math.sqrt(float(np.mean(reference**2)))
    exponent=np.frexp(np.abs(reference))[1]
    spacing=np.ldexp(np.ones_like(reference),np.maximum(exponent-8,-133))
    rounded=np.copysign(np.rint(np.abs(reference)/spacing)*spacing,reference)
    spacing=np.ldexp(np.ones_like(reference),np.maximum(np.frexp(np.abs(rounded))[1]-8,-133))
    budget=POLICY['bf16_ulp_multiplier']*spacing+POLICY['global_rms_allowance']*rms
    violations=delta>budget;row_rms=np.sqrt(np.mean(reference**2,axis=1));row_error=np.sqrt(np.mean((actual-reference)**2,axis=1))
    row_bad=row_error>POLICY['row_rmse_multiplier']*row_rms
    ratio=np.divide(row_error,row_rms,out=np.zeros_like(row_error),where=row_rms!=0)
    positions=np.argwhere(violations)[:32]
    worst=np.argpartition(delta.reshape(-1),-12)[-12:]
    worst=worst[np.argsort(delta.reshape(-1)[worst])[::-1]]
    def at(row,dim):
        return {'query_head':head,'absolute_query_position':1024+int(row),'feature':int(dim),'reference64':float(reference[row,dim]),
                'actual_FP32':float(actual[row,dim]),'absolute_error':float(delta[row,dim]),'coordinate_budget':float(budget[row,dim])}
    return {'assessed_elements':int(delta.size),'reference_RMS':rms,'reference_RMS_scope':'One entire1024×512 query head; fixed before evaluation',
            'finite':True,'coordinate_budget_pass':not bool(violations.any()),'row_budget_pass':not bool(row_bad.any()),
            'coordinate_violations':int(violations.sum()),'row_violations':int(row_bad.sum()),
            'relative_L2':float(np.linalg.norm(actual-reference)/np.linalg.norm(reference)) if rms else None,
            'absolute_error_quantiles':dict(zip(('p50','p95','p99','max'),np.quantile(delta,(.5,.95,.99,1)).tolist())),
            'max_row_RMSE_over_reference_RMS':float(ratio.max()),'zero_reference_rows':int((row_rms==0).sum()),
            'nonzero_error_on_zero_reference_rows':int(((row_rms==0)&(row_error>0)).sum()),
            'significant_error_count':int((delta>POLICY['global_rms_allowance']*rms).sum()),
            'first32_coordinate_violations':[at(r,d) for r,d in positions],
            'largest12_absolute_errors':[at(*np.unravel_index(i,delta.shape)) for i in worst],
            'BF16_rounding_floor_relative_L2':float(np.linalg.norm(rounded-reference)/np.linalg.norm(reference)) if rms else None}


def run(args,plan):
    began=time.monotonic();started=datetime.now(timezone.utc).isoformat()
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(RuntimeError('Bounded current same-input reference180s')));signal.alarm(180)
    require(os.environ.get('CUDA_VISIBLE_DEVICES')==UUID and len(os.sched_getaffinity(0))==1,'One leased exact GPU/CPU')
    from e2b_actor_density_v1 import inherited_leases
    leases=inherited_leases((0,))
    # Source snapshots and actual archive/operand bindings precede all arithmetic.
    reproduced=audit();old=read(AUDIT)
    require(all(reproduced[k]==v for k,v in old.items() if k not in ('started_utc','finished_utc','audit_resources','audit_source_sha256','actual_argv')),
            'Independently reproduced actual capture/archive contract')
    require(not args.output.exists(),'New retained output only');args.output.mkdir(parents=True)
    write(args.output/'executed-plan.json',plan)
    import numpy as np
    import torch
    from safetensors.torch import save_file
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    require(torch.cuda.get_device_capability(0)==(12,0),'Exact GPU capability')
    torch.cuda.set_per_process_memory_fraction(10*2**30/torch.cuda.get_device_properties(0).total_memory)
    flags=(torch.are_deterministic_algorithms_enabled(),torch.is_deterministic_algorithms_warn_only_enabled(),torch.backends.cuda.matmul.allow_tf32)
    torch.use_deterministic_algorithms(True,warn_only=False);torch.backends.cuda.matmul.allow_tf32=False
    reports=[];references={};fsum_checks=[]
    try:
        fixture=JOB/'worker/control/rank4.local.safetensors'
        key=torch.from_numpy(np.array(array(fixture,'attention.leaf.K')[0,0],copy=True)).to('cuda:0',dtype=torch.float64)
        value=torch.from_numpy(np.array(array(fixture,'attention.leaf.V')[0,0],copy=True)).to('cuda:0',dtype=torch.float64)
        mask=torch.from_numpy(np.array(array(fixture,'attention.efficient.mask')[0,0],copy=True)).to('cuda:0')
        require(key.shape==value.shape==(2048,512) and mask.shape==(1024,2048),'Actual selected full-tile geometry')
        for index,head in enumerate((20,21,22,23)):
            query=torch.from_numpy(np.array(array(fixture,'attention.efficient.Q')[0,index],copy=True)).to('cuda:0',dtype=torch.float64)
            incoming=torch.from_numpy(np.array(array(fixture,'attention.efficient.gO_FP32.selected')[0,index],copy=True)).to('cuda:0',dtype=torch.float64)
            scores=(query@key.T).masked_fill(~mask,-float('inf'))
            probability=torch.exp(scores-scores.max(-1,keepdim=True).values)
            probability=probability/probability.sum(-1,keepdim=True)
            dp=incoming@value.T
            residual=dp-dp.gather(-1,probability.argmax(-1,keepdim=True))
            ds=probability*(residual-(probability*residual).sum(-1,keepdim=True))
            reference=ds@key
            legacy=(probability*(dp-(probability*dp).sum(-1,keepdim=True)))@key
            forward=probability@value
            require(bool(torch.isfinite(probability).all()) and bool(torch.isfinite(ds).all()) and bool(torch.isfinite(reference).all())
                    and bool((probability.masked_select(~mask)==0).all()),'Finite/masked FP64 reference')
            ref=reference.cpu().numpy();arms={}
            for mode in ('control','candidate'):
                actual=np.array(array(JOB/'worker'/mode/'rank4.local.safetensors','attention.efficient.gQ_FP32.selected')[0,index],dtype=np.float64)
                arms[mode]=metrics(actual,ref,head)
            for row,dim in ((0,0),(1023,511)):
                terms=(ds[row]*key[:,dim]).cpu().tolist();accurate=math.fsum(terms);bound=8*2**-53*2048*math.fsum(abs(x) for x in terms)
                difference=abs(float(ref[row,dim])-accurate)
                require(difference<=max(bound,1e-30),'Conditional FP64 contraction/fsum consistency')
                fsum_checks.append({'head':head,'absolute_query_position':1024+row,'feature':dim,'absolute_difference':difference,
                                    'conditional_final_contraction_bound':bound,'scope':'Final represented dS×K only; not an exact softmax proof'})
            references[f'head{head}.gQ_reference64']=reference.cpu()
            references[f'head{head}.Y_reference64']=forward.cpu()
            report={'query_head':head,'metrics':arms,'stable_vs_legacy_FP64_gQ_max_difference':float((reference-legacy).abs().max()),
                    'candidate_pass':arms['candidate']['coordinate_budget_pass'] and arms['candidate']['row_budget_pass'],
                    'native_pass':arms['control']['coordinate_budget_pass'] and arms['control']['row_budget_pass']}
            reports.append(report)
            del scores,probability,dp,residual,ds,query,incoming,reference,legacy,forward
            if not report['candidate_pass']:
                break
        proof=args.output/'same-input-reference64.safetensors';save_file(references,str(proof))
    finally:
        torch.use_deterministic_algorithms(flags[0],warn_only=flags[1]);torch.backends.cuda.matmul.allow_tf32=flags[2]
    torch.cuda.synchronize()
    resources={'CPU_affinity':sorted(os.sched_getaffinity(0)),'Torch_threads':torch.get_num_threads(),'Torch_interop_threads':torch.get_num_interop_threads(),
               'wall_seconds':time.monotonic()-began,'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
               'max_allocator_reserved_bytes':torch.cuda.max_memory_reserved(0),'inherited_leases':leases}
    require(resources['wall_seconds']<=180 and resources['peak_RSS_bytes']<=16*2**30 and resources['max_allocator_reserved_bytes']<=10*2**30,
            'Actual bounded operation resources')
    passed=len(reports)==4 and all(r['candidate_pass'] for r in reports)
    result={'schema':'sft31_current_case1_same_input_FP64_gQ_v2','status':'ALL4_CANDIDATE_HEADS_SAME_INPUT_REFERENCE_PASS' if passed else 'FIRST_CANDIDATE_HEAD_REFERENCE_FAILURE_RETAINED',
            'started_utc':started,'finished_utc':datetime.now(timezone.utc).isoformat(),'plan_SHA256':sha(args.plan),'audit_SHA256':sha(AUDIT),
            'capture_C1_preserved':True,'same_represented_inputs_and_incoming':True,'selected_attention':old['selected_attention'],
            'policy':POLICY,'head_reports':reports,'unassessed_query_heads':[h for h in (20,21,22,23) if h not in [r['query_head'] for r in reports]],
            'conditional_fsum_checks':fsum_checks,'reference_proof':{'path':str(proof),'sha256':sha(proof),'bytes':proof.stat().st_size},
            'resources':resources,'flags_restored':(torch.are_deterministic_algorithms_enabled(),torch.is_deterministic_algorithms_warn_only_enabled(),torch.backends.cuda.matmul.allow_tf32)==flags,
            'new_FP64_GEMMs':5*len(reports),'new_SDPA_calls':0,'new_model_loads':0,'training_calls':0,'optimizer_calls':0,
            'original_full_gradient_gate':False,'training_quality':'UNMEASURED','performance_qualified':False,'promotion':False,
            'scope':'Saved FP32 efficient-SDPA gQ on identical represented BF16-cast operands/incoming and actual causal mask. Native/candidate error assessed separately. Excludes RoPE/norm/all-rank reduced gradients/full training and timing or energy gains.'}
    write(args.output/'result.json',result)
    require(sum(p.stat().st_size for p in args.output.rglob('*') if p.is_file())<=2**30,'Retained1GiB bound')
    signal.alarm(0);print(json.dumps({'status':result['status'],'head_passes':[{r['query_head']:[r['native_pass'],r['candidate_pass']]} for r in reports],'resources':resources}))


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',action='store_true');p.add_argument('--plan',type=Path);p.add_argument('--output',type=Path);a=p.parse_args()
    if not a.run:
        print(json.dumps({'default_off':True,'GPU_calls':0,'framework_imports':int('torch' in sys.modules)}));return
    require(a.plan and a.output,'Exact admitted plan/output');run(a,admission(a.plan))


if __name__=='__main__':
    main()
