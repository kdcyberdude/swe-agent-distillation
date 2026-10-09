"""Default-off same-score QK/normalization ablation, four fixed full512 gV rows."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
PREP=HERE/'sft31-probability-path-resume-20261008-preparation-v1.json'
ADMITTED=HERE/'sft31-probability-path-resume-20261008-admitted-plan-v2.json'
KEYS=[0,568,996,2046]
COORDINATES=[[996,284],[568,27],[0,0],[2046,0]]
ARMS=['control','tc','controlScore_tcNorm_tcProduct','tcScore_controlNorm_controlProduct']
TARGET={'physical_GPU':1,'UUID':'GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67','GPU_capability':[12,0]}
BUDGET={'CPU_threads':1,'host_RAM_GiB':8,'GPU_memory_MiB':4096,'allocator_reserved_GiB':3.5,'worker_seconds':170,'external_seconds':180,'performance_comparison':False}


def require(value,message):
    if not value:raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def read(path):return json.loads(Path(path).read_text())


def write(path,value):
    with Path(path).open('x') as f:json.dump(value,f,indent=2,allow_nan=False);f.write('\n')


def admitted(path):
    require(path.resolve()==ADMITTED,'Exact prospective root operation path required');plan=read(path);prep=read(PREP)
    require(plan['dispatch_allowed'] is True and plan['default_off'] is False and set(plan)-set(prep)=={'root_source_admission'},'Exact root source dispatch admission required')
    for k,v in prep.items():
        if k not in ('dispatch_allowed','default_off','source_sha256'):require(plan[k]==v,'Protected probability-path source/protocol changed: '+k)
    require(all(plan['source_sha256'].get(k)==v for k,v in prep['source_sha256'].items()),'Frozen source closure required')
    for inventory in ('source_sha256','fixture_sha256','reference_sha256'):
        for path,digest in plan[inventory].items():require(sha(path)==digest,'Pinned source/input/reference changed: '+path)
    review=plan['root_source_admission'];require(sha(review['path'])==review['sha256'],'Exact root source review required')
    require(plan['arms']==ARMS and plan['keys']==KEYS and plan['coordinates']==COORDINATES and plan['target']==TARGET and plan['budget']==BUDGET,'Exact original selector/resource scope required')
    return plan


def run(plan,output):
    began=time.monotonic();require(os.environ['CUDA_VISIBLE_DEVICES']==TARGET['UUID'] and os.environ['CUBLAS_WORKSPACE_CONFIG']==':4096:8' and len(os.sched_getaffinity(0))==1,'One inherited CPU/GPU1 strict environment required')
    from e2b_actor_density_v1 import inherited_leases
    leases=inherited_leases((1,));require(not output.exists(),'Append-only output required');output.mkdir()
    os.environ['TRITON_CACHE_DIR']=str(output/'triton-cache')
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    from sft31_deterministic_attention_resume_20261008 import restore_layout
    import sft31_centered_tc_operation_resume_20261008 as original_operation
    from sft31_gv_localization_control_resume_20261008 import make_control as original_control
    from sft31_probability_path_control_resume_20261008 import make_control as injected_control
    import sft31_probability_path_kernel_resume_20261008 as candidate
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    require(torch.version.git_version=='cf30153c4c131c8164ee7798e5022d810682e2cb' and torch.cuda.device_count()==1 and list(torch.cuda.get_device_capability())==[12,0],'Pinned Torch/SM120 required')
    properties=torch.cuda.get_device_properties(0);require(str(properties.uuid).removeprefix('GPU-').lower()==TARGET['UUID'].removeprefix('GPU-').lower(),'Actual GPU1 UUID differs')
    torch.cuda.set_per_process_memory_fraction(3.5*2**30/properties.total_memory)
    torch.use_deterministic_algorithms(True,warn_only=False);torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False;torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
    case=plan['case'];meta=read(case['metadata']);require(meta['configuration']==case['actual_configuration'] and meta['configuration']['window'] is None and meta['configuration']['scaling']==1.,'Original global causal2047/scale1 contract required')
    tensors={};witness={}
    with safe_open(case['arrays'],framework='pt',device='cpu') as f:
        for name in ('Q','K','V','gO'):
            cpu=f.get_tensor('attention.'+name);layout=case['actual_operand_layouts'][name];device=restore_layout(torch,cpu,layout,'cuda:0')
            before=hashlib.sha256(cpu.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest();after=hashlib.sha256(device.cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
            require(before==after and list(device.shape)==layout['shape'] and list(device.stride())==layout['stride'],'Same original represented BF16 operands/layout required')
            witness[name]=dict(shape=list(device.shape),stride=list(device.stride()),represented_bytes_sha256=before,restored_bytes_exact=True);tensors[name]=device
    q=tensors['Q'][0,8:16];k=tensors['K'][0,1];v=tensors['V'][0,1];go=tensors['gO'][0,:,8:16].transpose(0,1)
    keys=torch.tensor(KEYS,device='cuda',dtype=torch.long);exported={};records={arm:{} for arm in ARMS};baseline=[];bridges=[];compiled=[];kept={};shared={arm:torch.zeros((2047,512),dtype=torch.float32) for arm in ARMS}
    def equal(a,b):return torch.equal(a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8))
    def control(qq,gg,score_input=None):
        probability=torch.zeros((4,2047,2047),device='cuda',dtype=torch.float32);scores=torch.zeros_like(probability);parts=torch.zeros((4,64,4,512),device='cuda',dtype=torch.float32)
        def observed_p(p,first,last):probability[:,first:last].copy_(p);return p
        def observed_part(part,first,last):parts[:,first//32].copy_(part.index_select(1,keys));return part
        def observed_score(score,first,last):scores[:,first:last].copy_(score)
        if score_input is None:fn=original_control(original_operation,observed_p,observed_part,observed_score)
        else:fn=injected_control(original_operation,observed_p,observed_part,observed_score,lambda score,first,last:score_input[:,first:last].contiguous())
        local=fn(torch,qq,k,v,gg);selected=local[2].index_select(1,keys);del local
        return dict(probability=probability,full_scores=scores,gV_selected=selected,gV_tile_partials=parts)
    def remember(arm,index,result):
        records[arm][index]={name:result[name].cpu().contiguous() for name in ('probability','gV_selected','gV_tile_partials')}
        dense=torch.zeros((4,2047,512),device='cuda',dtype=torch.float32);dense.index_copy_(1,keys,result['gV_selected'])
        reduced=torch.zeros_like(dense[0])
        for head in range(4):reduced.add_(dense[head])
        shared[arm].add_(reduced.cpu())
    # All original baseline heads/rows/statistics/P must reproduce BEFORE hybrids.
    with safe_open(plan['baseline_localization_proof']['path'],framework='pt',device='cpu') as old:
        for gang,heads in enumerate(plan['cohort']['reverse_head_gangs']):
            index=heads[0]-8;qq=q[index:index+4];gg=go[index:index+4]
            native=control(qq,gg);tc=candidate.backward_selected(qq,k,v,gg,KEYS)
            compiled.extend(original_operation.artifact(tc['compiled'],output/'compiled-baseline',gang))
            checks={}
            for arm,result in (('control',native),('tc',tc)):
                checks[arm+'_P_full_exact']=equal(result['probability'].cpu(),old.get_tensor(arm+'_P_F32')[index:index+4])
                checks[arm+'_gV_per_head_full512_exact']=equal(result['gV_selected'].cpu(),old.get_tensor(arm+'_gV_per_head_F32')[index:index+4])
                checks[arm+'_tile_partials_exact']=equal(result['gV_tile_partials'].cpu(),old.get_tensor(arm+'_gV_tile_partials_F32')[index:index+4])
                checks[arm+'_selected_scores_exact']=equal(result['full_scores'].index_select(-1,keys).cpu(),old.get_tensor(arm+'_scores_selected_F32')[index:index+4])
                remember(arm,index,result);exported[arm+f'_gang{gang}_scores_F32']=result['full_scores'].cpu().contiguous()
            for j,name in enumerate(('row_max','denominator','centered_delta')):
                value=tc['statistics'][j].cpu().contiguous();checks[name+'_exact']=equal(value,old.get_tensor(f'gang{gang}_{name}_F32'));exported[f'gang{gang}_{name}_F32']=value
            baseline.append(dict(gang=gang,heads=heads,checks=checks,passed=all(checks.values())));kept[index]=(native,tc)
    with safe_open(plan['baseline_localization_proof']['path'],framework='pt',device='cpu') as old:
        final_checks={arm:equal(shared[arm].to(torch.bfloat16)[KEYS],old.get_tensor(arm+'_gV_selected_BF16')) and equal(shared[arm][KEYS],old.get_tensor(arm+'_gV_shared_F32')) for arm in ('control','tc')}
    baseline_ok=all(x['passed'] for x in baseline) and all(final_checks.values())
    if baseline_ok:
        for gang,heads in enumerate(plan['cohort']['reverse_head_gangs']):
            index=heads[0]-8;qq=q[index:index+4];gg=go[index:index+4];native,tc=kept[index]
            bridge=candidate.backward_selected(qq,k,v,gg,KEYS,score_input=tc['full_scores'])
            compiled.extend(original_operation.artifact(bridge['compiled'],output/'compiled-TC-score-bridge',gang))
            checks={name:equal(bridge[name],tc[name]) for name in ('probability','gV_selected','gV_tile_partials')}
            checks.update({name:equal(bridge['statistics'][j],tc['statistics'][j]) for j,name in enumerate(('row_max','denominator','centered_delta'))})
            torch_bridge=control(qq,gg,native['full_scores'])
            checks.update({'control_score_'+name:equal(torch_bridge[name],native[name]) for name in ('probability','gV_selected','gV_tile_partials')})
            bridges.append(dict(gang=gang,checks=checks,passed=all(checks.values())));del bridge,torch_bridge
    bridge_ok=baseline_ok and len(bridges)==2 and all(x['passed'] for x in bridges)
    if bridge_ok:
        for gang,heads in enumerate(plan['cohort']['reverse_head_gangs']):
            index=heads[0]-8;qq=q[index:index+4];gg=go[index:index+4];native,tc=kept[index]
            hybrid=candidate.backward_selected(qq,k,v,gg,KEYS,score_input=native['full_scores'])
            compiled.extend(original_operation.artifact(hybrid['compiled'],output/'compiled-control-score-TC-normalization',gang));remember(ARMS[2],index,hybrid)
            for j,name in enumerate(('row_max','denominator','centered_delta')):exported[f'controlScore_gang{gang}_{name}_F32']=hybrid['statistics'][j].cpu().contiguous()
            require(equal(torch.tril(hybrid['full_scores']),torch.tril(native['full_scores'])),'Every allowed injected score must remain byte-exact')
            del hybrid
            hybrid=control(qq,gg,tc['full_scores']);remember(ARMS[3],index,hybrid);del hybrid
    for arm in ARMS:
        if not records[arm]:continue
        exported[arm+'_P_F32']=torch.cat([records[arm][i]['probability'] for i in (0,4)])
        exported[arm+'_gV_per_head_F32']=torch.cat([records[arm][i]['gV_selected'] for i in (0,4)])
        exported[arm+'_gV_tile_partials_F32']=torch.cat([records[arm][i]['gV_tile_partials'] for i in (0,4)])
        exported[arm+'_gV_shared_F32']=shared[arm][KEYS].contiguous();exported[arm+'_gV_selected_BF16']=shared[arm].to(torch.bfloat16)[KEYS].contiguous()
    finite=True
    for name,value in exported.items():
        if '_scores_F32' in name:
            for row in range(2047):finite=finite and bool(torch.isfinite(value[:,row,:row+1]).all())
        else:finite=finite and bool(torch.isfinite(value).all())
    proof=output/'probability-path.safetensors';save_file({k:v.contiguous() for k,v in exported.items()},str(proof))
    payloads={k:dict(shape=list(v.shape),dtype=str(v.dtype),payload_sha256=hashlib.sha256(v.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()) for k,v in exported.items()}
    torch.cuda.synchronize();resources=dict(CPU_affinity=sorted(os.sched_getaffinity(0)),Torch_threads=torch.get_num_threads(),Torch_interop_threads=torch.get_num_interop_threads(),GPU_capability=list(torch.cuda.get_device_capability()),visible_UUID=TARGET['UUID'],peak_allocated_GPU_bytes=torch.cuda.max_memory_allocated(),peak_reserved_GPU_bytes=torch.cuda.max_memory_reserved(),peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,math_flags=dict(allow_tf32=torch.backends.cuda.matmul.allow_tf32,allow_bf16_reduced_precision_reduction=torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,allow_fp16_reduced_precision_reduction=torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction))
    require(resources['peak_reserved_GPU_bytes']<=3.5*2**30 and resources['peak_RSS_bytes']<=8*2**30,'Original bounded resources exceeded')
    result=dict(schema='sft31_consistent_probability_path_operation_v1',status='BASELINES_AND_SAME_SCORE_BRIDGES_PASS' if bridge_ok and finite else 'BASELINE_OR_SAME_SCORE_BRIDGE_FAILURE_RETAINED',plan_sha256=sha(ADMITTED),source_sha256=plan['source_sha256'],fixture_sha256=plan['fixture_sha256'],reference_sha256=plan['reference_sha256'],baseline_reproduction=baseline,final_baseline_BF16_rows_exact=final_checks,same_score_bridge_reproduction=bridges,hybrids_executed=bridge_ok,all_allowed_proofs_finite=finite,proof=dict(path=str(proof),sha256=sha(proof),tensors=payloads),input_witness=witness,compiled=compiled,resources=resources,wall_seconds=time.monotonic()-began,training_calls=0,optimizer_calls=0,performance_comparison=False,complete_VJP_qualified=False,quality_qualified=False,automatic_promotion=False,scope=plan['scope'])
    require(result['wall_seconds']<=170,'Original170s worker bound exceeded');write(output/'probability-path.json',result);return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true');parser.add_argument('--plan',type=Path);parser.add_argument('--output',type=Path);args=parser.parse_args()
    if not args.run:print('{"status":"DEFAULT_OFF","framework_imports":0,"GPU_calls":0,"fixture_reads":0}');return
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Original170s probability diagnostic bound')));signal.setitimer(signal.ITIMER_REAL,170)
    plan=admitted(args.plan);result=run(plan,args.output);print(json.dumps(dict(status=result['status'],wall_seconds=result['wall_seconds'],resources=result['resources'])))


if __name__=='__main__':main()
