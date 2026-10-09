"""Default-off gV-only probability/contraction localization on retained inputs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import signal
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
KEYS=[0,568,996,2046]
COORDINATES=[[996,284],[568,27],[0,0],[2046,0]]
ARMS=['control','tc','controlP_tcProduct','tcP_controlProduct']
BUDGET={'CPU_threads':1,'host_RAM_GiB':8,'GPU_memory_MiB':4096,'allocator_reserved_GiB':3.5,
    'worker_seconds':170,'external_seconds':180,'performance_comparison':False}
TARGET={'physical_GPU':1,'UUID':'GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67','GPU_capability':[12,0]}


def require(value,message):
    if not value:raise ValueError(message)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(2**20),b''):h.update(block)
    return h.hexdigest()


def read(path):return json.loads(Path(path).read_text())


def write(path,value):
    with Path(path).open('x') as f:json.dump(value,f,indent=2,allow_nan=False);f.write('\n')


def admitted(path):
    plan=read(path);require(plan['dispatch_allowed'] is True and plan['default_off'] is False,'Root operation admission required')
    require(str(path)==plan['admitted_plan_path'] and plan['target']==TARGET and plan['budget']==BUDGET
        and plan['keys']==KEYS and plan['coordinates']==COORDINATES and plan['arms']==ARMS,'Fixed localization route/caps/selectors required')
    prepared=read(plan['preparation']);require(sha(plan['preparation'])==plan['preparation_sha256'],'Frozen preparation changed')
    for name,value in prepared.items():
        if name not in ('dispatch_allowed','default_off','source_sha256'):
            require(plan[name]==value,'Protected localization field changed: '+name)
    require(set(plan)-set(prepared)=={'preparation','preparation_sha256','root_source_admission'},'Only exact root admission fields allowed')
    for inventory in ('fixture_sha256','reference_sha256'):
        require(plan[inventory]==prepared[inventory],'Exact original input/reference inventory')
    for inventory in ('source_sha256','fixture_sha256','reference_sha256'):
        for name,digest in prepared[inventory].items():require(plan[inventory].get(name)==digest and sha(name)==digest,'Pinned source/input/reference changed: '+name)
    root=plan['root_source_admission'];require(set(root)=={'path','sha256'} and sha(root['path'])==root['sha256'],'Pinned root review required')
    expected={**prepared['source_sha256'],plan['preparation']:plan['preparation_sha256'],root['path']:root['sha256']}
    require(plan['source_sha256']==expected,'Exact admitted source closure required')
    return plan


def run(args,plan):
    began=time.monotonic();signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('gV localization170s')))
    signal.setitimer(signal.ITIMER_REAL,170)
    require(os.environ['CUDA_VISIBLE_DEVICES']==TARGET['UUID'] and os.environ['CUBLAS_WORKSPACE_CONFIG']==':4096:8'
        and len(os.sched_getaffinity(0))==1,'One inherited CPU/SM120/strict workspace environment required')
    from e2b_actor_density_v1 import inherited_leases
    leases=inherited_leases((1,));require(not args.output.exists(),'Fresh output required');args.output.mkdir(parents=True)
    snapshots=args.output/'sources';snapshots.mkdir();source_map={}
    for name,digest in plan['source_sha256'].items():
        destination=snapshots/digest
        if not destination.exists():shutil.copyfile(name,destination)
        require(sha(destination)==digest,'Source archive changed');source_map[name]={'path':str(destination),'sha256':digest}
    shutil.copyfile(args.plan,args.output/'executed-plan.json');os.environ['TRITON_CACHE_DIR']=str(args.output/'triton-cache')
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    import sft31_centered_tc_operation_resume_20261008 as original_operation
    from sft31_deterministic_attention_resume_20261008 import restore_layout
    from sft31_gv_localization_control_resume_20261008 import make_control
    import sft31_gv_localization_kernel_v2_resume_20261008 as candidate
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    require(torch.version.git_version=='cf30153c4c131c8164ee7798e5022d810682e2cb' and torch.cuda.device_count()==1
        and list(torch.cuda.get_device_capability(0))==[12,0],'Pinned Torch/one SM120 device required')
    properties=torch.cuda.get_device_properties(0);actual_uuid=str(properties.uuid)
    require(actual_uuid.removeprefix('GPU-').lower()==TARGET['UUID'].removeprefix('GPU-').lower(),'Actual UUID differs')
    torch.cuda.set_per_process_memory_fraction(3.5*2**30/properties.total_memory)
    old=(torch.are_deterministic_algorithms_enabled(),torch.is_deterministic_algorithms_warn_only_enabled(),
        torch.backends.cuda.matmul.allow_tf32,torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction)
    torch.use_deterministic_algorithms(True,warn_only=False);torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    exported={};witness={};compilation=[];reproduction=[];gang_metadata=[]
    try:
        tensors={};meta=read(plan['case']['metadata']);require(meta['configuration']==plan['case']['actual_configuration'],'Original configuration differs')
        with safe_open(plan['case']['arrays'],framework='pt',device='cpu') as f:
            for name in ('Q','K','V','gO'):
                cpu=f.get_tensor('attention.'+name);layout=plan['case']['actual_operand_layouts'][name]
                device=restore_layout(torch,cpu,layout,'cuda:0')
                require(list(cpu.shape)==layout['shape'] and str(cpu.dtype)==layout['dtype'],'Captured BF16 shape differs')
                before=hashlib.sha256(cpu.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
                after=hashlib.sha256(device.cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
                require(before==after,'Represented input restore changed bytes')
                witness[name]={'shape':list(device.shape),'stride':list(device.stride()),'storage_offset':device.storage_offset(),
                    'represented_bytes_sha256':before,'restored_bytes_exact':True};tensors[name]=device
        q=tensors['Q'][0,8:16];k=tensors['K'][0,1];v=tensors['V'][0,1];go=tensors['gO'][0,:,8:16].transpose(0,1)
        shared={arm:torch.zeros((2047,512),dtype=torch.float32) for arm in ARMS}
        probability_cpu={'control':{},'tc':{}};score_cpu={'control':{},'tc':{}};component_cpu={'control':{},'tc':{}}
        head_values={arm:{} for arm in ARMS};tile_values={arm:{} for arm in ARMS}
        keys_device=torch.tensor(KEYS,device='cuda:0',dtype=torch.long)
        for gang,heads in enumerate(plan['cohort']['reverse_head_gangs']):
            index=heads[0]-8;qq=q[index:index+4];gg=go[index:index+4]
            control_p=torch.zeros((4,2047,2047),device='cuda:0',dtype=torch.float32)
            control_parts=torch.zeros((4,64,4,512),device='cuda:0',dtype=torch.float32)
            control_scores=torch.zeros((4,2047,4),device='cuda:0',dtype=torch.float32)
            def observed_p(p,first,last):control_p[:,first:last].copy_(p);return p
            def observed_part(part,first,last):control_parts[:,first//32].copy_(part.index_select(1,keys_device));return part
            def observed_score(score,first,last):control_scores[:,first:last].copy_(score.index_select(-1,keys_device))
            control=make_control(original_operation,observed_p,observed_part,observed_score)
            local=control(torch,qq,k,v,gg)
            control_v=local[2];del local
            tc=candidate.backward_selected(qq,k,v,gg,KEYS)
            probability_cpu['control'][index]=control_p.cpu().contiguous();probability_cpu['tc'][index]=tc['probability'].cpu().contiguous()
            score_cpu['control'][index]=control_scores.cpu().contiguous();score_cpu['tc'][index]=tc['scores_selected'].cpu().contiguous()
            component_cpu['tc'][index]=torch.stack([x.cpu() for x in tc['probability_components']])
            for j,name in enumerate(('row_max','denominator','centered_delta')):
                exported[f'gang{gang}_{name}_F32']=tc['statistics'][j].cpu().contiguous()
            def aggregate(arm,selected,dense=None):
                if dense is None:
                    dense=torch.zeros((4,2047,512),device='cuda:0',dtype=torch.float32)
                    dense.index_copy_(1,keys_device,selected)
                reduced=torch.zeros_like(dense[0])
                for head in range(4):reduced.add_(dense[head])
                shared[arm].add_(reduced.cpu())
                head_values[arm][index]=selected.cpu().contiguous()
            aggregate('control',control_v.index_select(1,keys_device),control_v)
            aggregate('tc',tc['gV_selected'])
            tile_values['control'][index]=control_parts.cpu().contiguous();tile_values['tc'][index]=tc['gV_tile_partials'].cpu().contiguous()
            compilation.extend(original_operation.artifact(tc['compiled'],args.output/'compiled',gang))
            require(tc['private_parts_bytes']==4194304 and tc['probability_bytes']==67043344,'Compressed exact allocation ledger differs')
            gang_metadata.append({'gang':gang,'heads':heads,'private_parts_bytes':tc['private_parts_bytes'],
                'probability_bytes':tc['probability_bytes'],'original_gradient_arithmetic_retained':True})
            # Statistics must reproduce before injection. The complete shared
            # baseline byte gate below precedes independent CPU hybrid assessment.
            with safe_open(plan['retained_TC_proof']['path'],framework='pt',device='cpu') as f:
                for j,name in enumerate(('row_max','denominator','centered_delta')):
                    expected=f.get_tensor(f'gang{gang}_{name}_F32')
                    actual=exported[f'gang{gang}_{name}_F32']
                    require(torch.equal(expected.view(torch.uint8),actual.view(torch.uint8)),'Original TC statistics bytes not reproduced')
            hybrid_tc=candidate.backward_selected(qq,k,v,gg,KEYS,control_p)
            component_cpu['control'][index]=torch.stack([x.cpu() for x in hybrid_tc['probability_components']])
            require(torch.equal(hybrid_tc['probability'].view(torch.uint8),control_p.view(torch.uint8)),'Injected control P bytes differ')
            aggregate('controlP_tcProduct',hybrid_tc['gV_selected'])
            tile_values['controlP_tcProduct'][index]=hybrid_tc['gV_tile_partials'].cpu().contiguous()
            compilation.extend(original_operation.artifact(hybrid_tc['compiled'],args.output/'compiled-hybrid',gang))
            hybrid_parts=torch.zeros_like(control_parts)
            def injected_p(p,first,last):return tc['probability'][:,first:last].contiguous()
            def hybrid_part(part,first,last):hybrid_parts[:,first//32].copy_(part.index_select(1,keys_device));return part
            hybrid_control=make_control(original_operation,injected_p,hybrid_part,lambda *_:None)
            local=hybrid_control(torch,qq,k,v,gg)
            aggregate('tcP_controlProduct',local[2].index_select(1,keys_device),local[2]);del local
            tile_values['tcP_controlProduct'][index]=hybrid_parts.cpu().contiguous()
            del hybrid_tc,tc,control_v,control_p,control_parts,hybrid_parts,control_scores
        for arm in ARMS:
            exported[arm+'_gV_shared_F32']=shared[arm][KEYS].contiguous()
            exported[arm+'_gV_selected_BF16']=shared[arm].to(torch.bfloat16)[KEYS].contiguous()
            exported[arm+'_gV_per_head_F32']=torch.cat([head_values[arm][i] for i in (0,4)])
            exported[arm+'_gV_tile_partials_F32']=torch.cat([tile_values[arm][i] for i in (0,4)])
        for arm in ('control','tc'):
            exported[arm+'_P_F32']=torch.cat([probability_cpu[arm][i] for i in (0,4)])
            exported[arm+'_scores_selected_F32']=torch.cat([score_cpu[arm][i] for i in (0,4)])
            exported[arm+'_P_components_BF16']=torch.cat([component_cpu[arm][i] for i in (0,4)],dim=1)
        with safe_open(plan['retained_TC_proof']['path'],framework='pt',device='cpu') as f:
            for arm,oldarm in zip(('control','tc'),original_operation.ARMS):
                expected=f.get_tensor(oldarm+'_gV')[0,0,KEYS].contiguous()
                actual=exported[arm+'_gV_selected_BF16']
                equal=torch.equal(expected.view(torch.uint8),actual.view(torch.uint8))
                reproduction.append({'arm':arm,'all4_selected_key_rows_BF16_bytes_exact':equal,
                    'elements':2048,'actual_sha256':hashlib.sha256(actual.view(torch.uint8).numpy().tobytes()).hexdigest(),
                    'retained_sha256':hashlib.sha256(expected.view(torch.uint8).numpy().tobytes()).hexdigest()})
        baseline_ok=all(x['all4_selected_key_rows_BF16_bytes_exact'] for x in reproduction)
        finite=all(bool(torch.isfinite(x).all()) for name,x in exported.items() if not name.endswith('_scores_selected_F32'))
        for arm in ('control','tc'):
            for slot,key_index in enumerate(KEYS):
                require(bool(torch.isfinite(exported[arm+'_scores_selected_F32'][:,key_index:,slot]).all()),'Allowed selected scores must be finite')
        proof=args.output/'gv-localization.safetensors';save_file(exported,str(proof))
        metadata={name:{'shape':list(value.shape),'dtype':str(value.dtype),
            'payload_sha256':hashlib.sha256(value.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()} for name,value in exported.items()}
    finally:
        torch.use_deterministic_algorithms(old[0],warn_only=old[1]);torch.backends.cuda.matmul.allow_tf32=old[2]
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=old[3]
    torch.cuda.synchronize()
    record={'schema':'sft31_gV_localization_operation_v1','status':'SCALAR_BASELINE_REPRODUCTION_PASS' if baseline_ok and finite else 'BASELINE_OR_FINITE_FAILURE_RETAINED',
        'plan_sha256':sha(args.plan),'worker_sha256':sha(__file__),'target':TARGET,'actual_UUID':actual_uuid,
        'CPU_affinity':sorted(os.sched_getaffinity(0)),'Torch_threads':torch.get_num_threads(),'Torch_interop_threads':torch.get_num_interop_threads(),
        'inherited_leases':leases,'lease_FD_paths':{str(fd):os.readlink('/proc/self/fd/'+str(fd)) for fd in leases},
        'source_snapshots':source_map,'inputs':witness,'arms':ARMS,'keys':KEYS,'coordinates':COORDINATES,
        'cohort':plan['cohort'],'baseline_reproduction':reproduction,'finite':finite,'gangs':gang_metadata,'compiled':compilation,
        'proof':{'path':str(proof),'sha256':sha(proof),'tensors':metadata},'wall_seconds':time.monotonic()-began,
        'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'max_allocator_reserved_bytes':torch.cuda.max_memory_reserved(0),
        'max_allocator_allocated_bytes':torch.cuda.max_memory_allocated(0),'flags_restored':
        (torch.are_deterministic_algorithms_enabled(),torch.is_deterministic_algorithms_warn_only_enabled(),torch.backends.cuda.matmul.allow_tf32,torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction)==old,
        'complete_VJP_qualified':False,'training_quality_qualified':False,'performance_comparison':False,'promotion':False,
        'hybrid_accuracy_assessed':False,'GPU6_context_created':False,'actual_native_SDPA_instruction_identity_claimed':False}
    require(record['wall_seconds']<=170 and record['peak_RSS_bytes']<=8*2**30
        and record['max_allocator_reserved_bytes']<=3.5*2**30,'Bounded worker resource limit')
    write(args.output/'gv-localization.json',record);signal.setitimer(signal.ITIMER_REAL,0)
    require(baseline_ok and finite,'Scalar baseline reproduction/finite failed; no hybrid attribution permitted')
    print(json.dumps({'status':record['status'],'hybrid_accuracy_assessed':False}))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--plan',type=Path);p.add_argument('--output',type=Path);p.add_argument('--run',action='store_true');a=p.parse_args()
    if not a.run:print('{"status":"DEFAULT_OFF","GPU_calls":0,"fixture_arrays_read":false}');return
    require(a.plan and a.output,'Explicit plan/output required');run(a,admitted(a.plan.resolve()))


if __name__=='__main__':main()
