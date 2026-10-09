"""Default-off passive online-statistics score capture; no hybrid qualification."""
import argparse
import hashlib
import os
from pathlib import Path
import resource
import signal
import time

from sft31_probability_path_operation_resume_20261008 import (
    HERE, ROOT, TARGET, BUDGET, KEYS, require, read, sha, write,
)

PREP = HERE/'sft31-probability-path-stats-resume-20261008-preparation-v1.json'
ADMITTED = HERE/'sft31-probability-path-stats-resume-20261008-admitted-plan-v2.json'


def admitted(path):
    require(path.resolve() == ADMITTED, 'Exact prospective root statistics-score operation')
    prep, plan = read(PREP), read(path)
    require(prep['default_off'] is True and prep['dispatch_allowed'] is False
        and plan['default_off'] is False and plan['dispatch_allowed'] is True
        and set(plan)-set(prep) == {'root_source_admission'}, 'Exact root source admission additions')
    for key, value in prep.items():
        if key not in ('default_off','dispatch_allowed','source_sha256'):
            require(plan[key] == value, 'Protected score-localization field: '+key)
    require(all(plan['source_sha256'].get(k) == v for k,v in prep['source_sha256'].items()), 'Frozen sources omitted/replaced')
    for inventory in ('source_sha256','fixture_sha256','reference_sha256'):
        for name,digest in plan[inventory].items():require(sha(name) == digest, 'Pinned source/represented reference changed: '+name)
    review=plan['root_source_admission'];require(set(review)=={'path','sha256'} and sha(review['path'])==review['sha256'], 'Actual root source review')
    require(plan['target']==TARGET and plan['budget']==BUDGET and plan['keys']==KEYS, 'Original bounded route/selector')
    return plan


def run(plan, output):
    began=time.monotonic()
    require(os.environ['CUDA_VISIBLE_DEVICES']==TARGET['UUID'] and os.environ['CUBLAS_WORKSPACE_CONFIG']==':4096:8'
        and len(os.sched_getaffinity(0))==1, 'One inherited GPU1/CPU1 strict environment')
    from e2b_actor_density_v1 import inherited_leases
    inherited_leases((1,));require(not output.exists(),'Append-only output');output.mkdir()
    os.environ['TRITON_CACHE_DIR']=str(output/'triton-cache')
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    from sft31_deterministic_attention_resume_20261008 import restore_layout
    import sft31_probability_path_stats_kernel_resume_20261008 as passive
    import sft31_probability_path_kernel_resume_20261008 as original
    from sft31_centered_tc_operation_resume_20261008 import artifact
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    require(torch.version.git_version=='cf30153c4c131c8164ee7798e5022d810682e2cb'
        and torch.cuda.device_count()==1 and list(torch.cuda.get_device_capability())==[12,0], 'Pinned Torch/SM120')
    properties=torch.cuda.get_device_properties(0)
    require(str(properties.uuid).removeprefix('GPU-').lower()==TARGET['UUID'].removeprefix('GPU-').lower(), 'Actual GPU1 UUID')
    torch.cuda.set_per_process_memory_fraction(3.5*2**30/properties.total_memory)
    torch.use_deterministic_algorithms(True,warn_only=False)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
    case=plan['case'];metadata=read(case['metadata'])
    require(metadata['configuration']==case['actual_configuration'] and case['actual_configuration']['window'] is None
        and case['actual_configuration']['scaling']==1., 'Original global2047 causal/scale1 contract')
    inputs={};witness={}
    with safe_open(case['arrays'],framework='pt',device='cpu') as file:
        for name in ('Q','K','V','gO'):
            cpu=file.get_tensor('attention.'+name);layout=case['actual_operand_layouts'][name]
            device=restore_layout(torch,cpu,layout,'cuda:0')
            before=hashlib.sha256(cpu.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
            after=hashlib.sha256(device.cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
            require(before==after and list(device.shape)==layout['shape'] and list(device.stride())==layout['stride'], 'Original represented operand/layout')
            witness[name]=dict(shape=list(device.shape),stride=list(device.stride()),represented_bytes_sha256=before,restored_bytes_exact=True)
            inputs[name]=device
    query=inputs['Q'][0,8:16];key=inputs['K'][0,1];value=inputs['V'][0,1]
    incoming=inputs['gO'][0,:,8:16].transpose(0,1)
    exported={};baselines=[];bridge_checks=[];compiled=[];kept={}
    shared={arm:torch.zeros((2047,512),dtype=torch.float32) for arm in ('tc','statisticsScore')}
    records={arm:{} for arm in shared}
    key_tensor=torch.tensor(KEYS,device='cuda',dtype=torch.long)
    def equal(a,b):return torch.equal(a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8))
    def remember(arm,index,result):
        records[arm][index]={name:result[name].cpu().contiguous() for name in ('probability','gV_selected','gV_tile_partials')}
        full=torch.zeros((4,2047,512),device='cuda',dtype=torch.float32);full.index_copy_(1,key_tensor,result['gV_selected'])
        reduced=torch.zeros_like(full[0])
        for head in range(4):reduced.add_(full[head])
        shared[arm].add_(reduced.cpu())
    # The original statistics/gradient/P/full512 contraction must reproduce first.
    with safe_open(plan['baseline_localization_proof']['path'],framework='pt',device='cpu') as old, \
            safe_open(plan['gradient_score_proof']['path'],framework='pt',device='cpu') as recorded:
        for gang,heads in enumerate(plan['cohort']['reverse_head_gangs']):
            index=heads[0]-8;qq=query[index:index+4];gg=incoming[index:index+4]
            result=passive.backward_selected(qq,key,value,gg,KEYS)
            compiled.extend(artifact(result['compiled'],output/'compiled-passive-statistics',gang))
            checks={}
            for new,oldname in (('probability','tc_P_F32'),('gV_selected','tc_gV_per_head_F32'),('gV_tile_partials','tc_gV_tile_partials_F32')):
                checks[new+'_exact']=equal(result[new].cpu(),old.get_tensor(oldname)[index:index+4])
            checks['full_gradient_scores_exact']=equal(result['full_scores'].cpu(),recorded.get_tensor(f'tc_gang{gang}_scores_F32'))
            checks['selected_gradient_scores_exact']=equal(result['full_scores'].index_select(-1,key_tensor).cpu(),old.get_tensor('tc_scores_selected_F32')[index:index+4])
            for j,name in enumerate(('row_max','denominator','centered_delta')):
                x=result['statistics'][j].cpu().contiguous();checks[name+'_exact']=equal(x,old.get_tensor(f'gang{gang}_{name}_F32'))
                exported[f'gang{gang}_{name}_F32']=x
            exported[f'gang{gang}_statistics_scores_F32']=result['statistics_scores'].cpu().contiguous()
            exported[f'gang{gang}_gradient_scores_F32']=result['full_scores'].cpu().contiguous()
            remember('tc',index,result);baselines.append(dict(gang=gang,heads=heads,checks=checks,passed=all(checks.values())))
            kept[index]=result
        final_checks=dict(shared_F32_exact=equal(shared['tc'][KEYS],old.get_tensor('tc_gV_shared_F32')),
            final_BF16_exact=equal(shared['tc'].to(torch.bfloat16)[KEYS],old.get_tensor('tc_gV_selected_BF16')))
    baseline_ok=all(x['passed'] for x in baselines) and all(final_checks.values())
    if baseline_ok:
        # Use the UNCHANGED old score-injection kernel for this bridge. Passive
        # recording is never added to its loaded-score normalization context.
        for gang,heads in enumerate(plan['cohort']['reverse_head_gangs']):
            index=heads[0]-8;native=kept[index]
            bridge=original.backward_selected(query[index:index+4],key,value,incoming[index:index+4],KEYS,
                score_input=native['statistics_scores'])
            compiled.extend(artifact(bridge['compiled'],output/'compiled-original-statistics-score-bridge',gang))
            checks={name:equal(bridge[name],native[name]) for name in ('probability','gV_selected','gV_tile_partials')}
            for j,name in enumerate(('row_max','denominator','centered_delta')):
                checks[name+'_exact']=equal(bridge['statistics'][j],native['statistics'][j])
                exported[f'gang{gang}_statisticsScore_{name}_F32']=bridge['statistics'][j].cpu().contiguous()
            bridge_checks.append(dict(gang=gang,heads=heads,checks=checks,all_outputs_exact=all(checks.values())))
            remember('statisticsScore',index,bridge);del bridge
    for arm in records:
        if not records[arm]:continue
        exported[arm+'_P_F32']=torch.cat([records[arm][i]['probability'] for i in (0,4)])
        exported[arm+'_gV_per_head_F32']=torch.cat([records[arm][i]['gV_selected'] for i in (0,4)])
        exported[arm+'_gV_tile_partials_F32']=torch.cat([records[arm][i]['gV_tile_partials'] for i in (0,4)])
        exported[arm+'_gV_shared_F32']=shared[arm][KEYS].contiguous()
        exported[arm+'_gV_selected_BF16']=shared[arm].to(torch.bfloat16)[KEYS].contiguous()
    finite=True
    for name,x in exported.items():
        if '_scores_F32' in name:
            for row in range(2047):finite=finite and bool(torch.isfinite(x[:,row,:row+1]).all())
        else:finite=finite and bool(torch.isfinite(x).all())
    proof=output/'statistics-score.safetensors';save_file({k:v.contiguous() for k,v in exported.items()},str(proof))
    payload={k:dict(shape=list(v.shape),dtype=str(v.dtype),payload_sha256=hashlib.sha256(v.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()) for k,v in exported.items()}
    torch.cuda.synchronize()
    resources=dict(CPU_affinity=sorted(os.sched_getaffinity(0)),Torch_threads=torch.get_num_threads(),Torch_interop_threads=torch.get_num_interop_threads(),
        GPU_capability=list(torch.cuda.get_device_capability()),visible_UUID=TARGET['UUID'],peak_allocated_GPU_bytes=torch.cuda.max_memory_allocated(),
        peak_reserved_GPU_bytes=torch.cuda.max_memory_reserved(),peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
    require(resources['peak_reserved_GPU_bytes']<=3.5*2**30 and resources['peak_RSS_bytes']<=8*2**30,'Original bounded resources')
    result=dict(schema='sft31_statistics_vs_gradient_score_operation_v1',
        status='EXACT_PASSIVE_BASELINE_SCORE_LOCALIZATION_RECORDED' if baseline_ok and finite else 'PASSIVE_BASELINE_OR_FINITE_FAILURE_RETAINED',
        plan_sha256=sha(ADMITTED),source_sha256=plan['source_sha256'],fixture_sha256=plan['fixture_sha256'],reference_sha256=plan['reference_sha256'],
        baseline_reproduction=baselines,final_baseline_rows_exact=final_checks,baseline_passed=baseline_ok,
        original_statistics_score_loaded_bridge=bridge_checks,original_gradient_score_loaded_bridge_failure_retained=plan['previous_failed_bridge'],
        control_original_baseline_and_bridge_reused=plan['control_reuse'],all_allowed_proofs_finite=finite,
        proof=dict(path=str(proof),sha256=sha(proof),tensors=payload),input_witness=witness,compiled=compiled,resources=resources,
        wall_seconds=time.monotonic()-began,hybrids_executed=False,training_calls=0,optimizer_calls=0,
        complete_VJP_qualified=False,quality_qualified=False,performance_comparison=False,automatic_promotion=False,
        original_same_score_bridge_qualification_failed=True,scope=plan['scope'])
    require(result['wall_seconds']<=170,'Original170s cost bound');write(output/'statistics-score.json',result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true')
    parser.add_argument('--plan',type=Path);parser.add_argument('--output',type=Path);args=parser.parse_args()
    if not args.run:
        print('{"status":"DEFAULT_OFF","framework_imports":0,"fixture_reads":0,"GPU_calls":0}');return
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Original170s passive score bound')))
    signal.setitimer(signal.ITIMER_REAL,170);result=run(admitted(args.plan),args.output)
    print(result['status'])


if __name__=='__main__':main()
