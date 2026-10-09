"""Default-off tiled FP64 global-attention shared-K/V reference; no native run."""
import argparse
import json
import math
import os
from pathlib import Path
import resource
import shutil
import signal
import sys
import time
from sft31_pivot_gq_gang_operation_resume_20261008 import HERE, ROOT, UUID, sha, write


def one_kv_reference(torch, query, key, value, incoming, query_tile=64, check_coordinates=()):
    assert query.dtype == key.dtype == value.dtype == incoming.dtype == torch.float64
    assert query.shape == incoming.shape and query.shape[1] == 8 and key.shape == value.shape
    assert key.shape[0] == key.shape[1] == 1 and key.shape[2:] == query.shape[2:]
    length, width = key.shape[2:]
    grad_key, grad_value = torch.zeros_like(key), torch.zeros_like(value)
    terms = {coordinate: [] for coordinate in check_coordinates}
    masks_finite, singleton_zero, tiles = True, True, 0
    for head in (0, 4):
        for start in range(0, length, query_tile):
            end = min(start + query_tile, length)
            q, g = query[:, head:head+4, start:end], incoming[:, head:head+4, start:end]
            k, v = key[:, :, :end], value[:, :, :end]
            allowed = torch.arange(end, device=query.device)[None, :] <= torch.arange(start,end,device=query.device)[:,None]
            scores = q @ k.transpose(-1,-2)
            scores = scores.masked_fill(~allowed, -float('inf'))
            p = torch.exp(scores-scores.max(-1,keepdim=True).values)
            p = p/p.sum(-1,keepdim=True)
            dp = g @ v.transpose(-1,-2)
            residual = dp-dp.gather(-1,p.argmax(-1,keepdim=True))
            ds = p*(residual-(p*residual).sum(-1,keepdim=True))
            grad_key[:, :, :end].add_((ds.transpose(-1,-2) @ q).sum(1,keepdim=True))
            grad_value[:, :, :end].add_((p.transpose(-1,-2) @ g).sum(1,keepdim=True))
            active = [c for c in check_coordinates if c[1] < end]
            if active:
                arrays = [(ds if c[0]=='gK' else p)[...,c[1]] * (q if c[0]=='gK' else g)[...,c[2]] for c in active]
                represented_terms = torch.stack(arrays).detach().cpu().tolist()
                for coordinate, batch in zip(active,represented_terms):
                    terms[coordinate].extend(x for h in batch[0] for x in h)
            # Check source predicates without per-tile device synchronization.
            valid = torch.isfinite(p).all() & torch.isfinite(ds).all() & (p.masked_select(~allowed)==0).all()
            masks_finite = valid if isinstance(masks_finite,bool) else masks_finite & valid
            if start == 0:
                zero = (ds[:,:,0]==0).all() & (p[:,:,0,0]==1).all()
                singleton_zero = zero if isinstance(singleton_zero,bool) else singleton_zero & zero
            tiles += 1
    return grad_key,grad_value,terms,{'tiles':tiles,'probability_mask_and_finite':bool(masks_finite),
        'query0_dS_exact_zero':bool(singleton_zero),'key0_total_gradient_not_forced_zero':True}


def admitted(path):
    plan=json.loads(Path(path).read_text())
    assert plan['schema']=='sft31_full_KV_reference_operation_plan_v1' and plan['dispatch_allowed'] is True
    assert sha(plan['preparation'])==plan['preparation_sha256']; original=json.loads(Path(plan['preparation']).read_text())
    for n in ('case','target','budget','reference_contract','policy','fixture_sha256','reference_sha256','reference_crosschecks','retained_outputs'):
        assert plan[n]==original[n],n
    assert plan['target']=={'physical_GPU':3,'UUID':UUID,'GPU_capability':[8,9]}
    assert plan['budget']=={'CPU_threads':2,'host_RAM_GiB':8,'GPU_NVML_added_GiB':4,'GPU_allocator_limit_GiB':3.5,
        'wall_seconds':180,'worker_deadline_seconds':170,'performance_comparison':False}
    assert plan['case']['rank'] in (2,3) and plan['case']['tokens']=={2:1024,3:2047}[plan['case']['rank']]
    assert plan['reference_contract']['query_tile']==64 and plan['reference_contract']['head_tile']==4
    for n,d in original['source_sha256'].items():assert plan['source_sha256'][n]==d
    assert plan['source_sha256'][str(Path(__file__).resolve())]==sha(__file__)
    return plan


def run(args,plan):
    began=time.monotonic();signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(RuntimeError('FP64reference170s')));signal.alarm(170)
    assert os.environ['CUDA_VISIBLE_DEVICES']==UUID and len(os.sched_getaffinity(0))==2
    from e2b_actor_density_v1 import inherited_leases
    leases=inherited_leases((3,))
    for inventory in ('source_sha256','fixture_sha256','reference_sha256'):
        for n,d in plan[inventory].items():assert sha(n)==d,n
    assert not args.output.exists();args.output.mkdir(parents=True);directory=args.output/'source_snapshots';directory.mkdir();snapshots={}
    for i,(n,d) in enumerate(plan['source_sha256'].items()):
        q=directory/f'{i:03d}-{Path(n).name}';shutil.copyfile(n,q);assert sha(q)==d;snapshots[n]={'snapshot':str(q),'sha256':d}
    shutil.copyfile(args.plan,args.output/'executed-plan.json')
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    torch.set_num_threads(2);assert torch.version.git_version=='cf30153c4c131c8164ee7798e5022d810682e2cb'
    assert torch.cuda.get_device_capability(0)==(8,9)
    torch.cuda.set_per_process_memory_fraction(3.5*2**30/torch.cuda.get_device_properties(0).total_memory)
    flags=(torch.are_deterministic_algorithms_enabled(),torch.is_deterministic_algorithms_warn_only_enabled(),
        torch.backends.cuda.matmul.allow_tf32,torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction)
    torch.use_deterministic_algorithms(True,warn_only=False);torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    try:
        case=plan['case'];metadata=json.loads(Path(case['metadata']).read_text());length=case['tokens']
        assert metadata['configuration']==case['actual_configuration']
        assert metadata['configuration']['window'] is None and metadata['configuration']['scaling']==1.
        assert {n:metadata['layouts']['attention.'+n] for n in ('Q','K','V','gO')}==case['actual_operand_layouts']
        with safe_open(case['arrays'],framework='pt',device='cpu') as capture:
            inputs={n:capture.get_tensor('attention.'+n) for n in ('Q','K','V','gO')}
        assert all(t.dtype==torch.bfloat16 and bool(torch.isfinite(t).all()) for t in inputs.values())
        assert inputs['Q'].shape==(1,32,length,512) and inputs['K'].shape==inputs['V'].shape==(1,4,length,512)
        assert inputs['gO'].shape==(1,length,32,512)
        outputs={'gK_reference64':torch.empty(1,4,length,512,dtype=torch.float64),
            'gV_reference64':torch.empty(1,4,length,512,dtype=torch.float64)};reports=[]
        for kv in range(4):
            query=inputs['Q'][:,kv*8:(kv+1)*8].to('cuda:0',dtype=torch.float64)
            incoming=inputs['gO'][:,:,kv*8:(kv+1)*8].transpose(1,2).to('cuda:0',dtype=torch.float64)
            key=inputs['K'][:,kv:kv+1].to('cuda:0',dtype=torch.float64);value=inputs['V'][:,kv:kv+1].to('cuda:0',dtype=torch.float64)
            coordinates=[(c['output'],c['key'],c['feature']) for c in plan['reference_crosschecks'] if c['KV_head']==kv]
            gk,gv,terms,checks=one_kv_reference(torch,query,key,value,incoming,64,coordinates)
            assert checks['probability_mask_and_finite'] and checks['query0_dS_exact_zero']
            assert bool(torch.isfinite(gk).all()) and bool(torch.isfinite(gv).all())
            for name,tensor in [('gK_reference64',gk),('gV_reference64',gv)]:outputs[name][:,kv:kv+1].copy_(tensor.cpu())
            final_checks=[]
            for coordinate,terms64 in terms.items():
                output,key_index,feature=coordinate;ref=float(outputs[output+'_reference64'][0,kv,key_index,feature])
                exact_sum=math.fsum(terms64);absolute_sum=math.fsum(abs(x) for x in terms64)
                operations=len(terms64)+checks['tiles']+8;u=2**-53;gamma=operations*u/(1-operations*u)
                bound=8*gamma*absolute_sum
                assert abs(ref-exact_sum)<=bound
                final_checks.append({'output':output,'KV_head':kv,'key':key_index,'feature':feature,'reference64':ref,
                    'fsum_same_represented_F64_terms':exact_sum,'absolute_difference':abs(ref-exact_sum),
                    'term_count':len(terms64),'sum_absolute_terms':absolute_sum,'conditional_final_sum_bound':bound})
            reports.append({'KV_head':kv,**checks,'conditional_final_contraction_checks':final_checks})
            del query,key,value,incoming,gk,gv,terms
        anchors={n:float(t.square().mean().sqrt()) for n,t in outputs.items()}
        proof=args.output/'full-kv-reference64.safetensors';save_file(outputs,str(proof))
    finally:
        torch.use_deterministic_algorithms(flags[0],warn_only=flags[1]);torch.backends.cuda.matmul.allow_tf32=flags[2]
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=flags[3]
    torch.cuda.synchronize()
    result={'schema':'sft31_full_KV_reference_operation_result_v1','status':'FP64_SHARED_KV_REFERENCE_READY_FOR_INDEPENDENT_READER',
        'plan_sha256':sha(args.plan),'worker_sha256':sha(__file__),'target':plan['target'],'case_rank':case['rank'],'tokens':length,
        'CPU_affinity':sorted(os.sched_getaffinity(0)),'inherited_leases':leases,'source_snapshots':snapshots,
        'reference_contract':plan['reference_contract'],'reference_crosschecks':plan['reference_crosschecks'],
        'reference_proof':str(proof),'reference_proof_sha256':sha(proof),'reference_global_RMS':anchors,'KV_reports':reports,
        'output_tensor_metadata':{n:{'shape':list(t.shape),'dtype':str(t.dtype),'bytes_sha256':__import__('hashlib').sha256(t.view(torch.uint8).numpy().tobytes()).hexdigest()} for n,t in outputs.items()},
        'new_native_SDPA_calls':0,'candidate_errors_assessed':False,'complete_VJP_qualified':False,'training_quality':'UNMEASURED',
        'promotion':False,'performance_comparison':False,'flags_restored':(torch.are_deterministic_algorithms_enabled(),torch.is_deterministic_algorithms_warn_only_enabled(),torch.backends.cuda.matmul.allow_tf32,torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction)==flags,
        'wall_seconds':time.monotonic()-began,'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        'max_allocator_reserved_bytes':torch.cuda.max_memory_reserved(0)}
    assert result['wall_seconds']<=170 and result['peak_RSS_bytes']<=8*2**30
    write(args.output/'full-kv-reference.json',result);signal.alarm(0);print(json.dumps({'status':result['status'],'complete_VJP_qualified':False}))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--plan',type=Path);parser.add_argument('--output',type=Path);parser.add_argument('--run',action='store_true');args=parser.parse_args()
    if not args.run:print(json.dumps({'dispatch_allowed':False,'Torch_imported':'torch' in sys.modules,'arrays_read':False}));return
    assert args.plan and args.output;run(args,admitted(args.plan))


if __name__=='__main__':main()
