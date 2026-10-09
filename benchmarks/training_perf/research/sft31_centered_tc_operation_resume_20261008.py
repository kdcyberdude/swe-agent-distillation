"""Default-off retained full-GQA-group centered backward correctness screen."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import shutil
import signal
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ARMS = ('explicit_uncentered_F32_normalized_probability_control', 'value_centered_three_BF16_one_wide_operand')
FIELDS = ('schema','case','target','budget','cohort','policy','arms','repeats','strategy','reference_global_RMS',
          'reference_admission','fixture_sha256','reference_sha256','algorithm','workspace','qualification')


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''): digest.update(block)
    return digest.hexdigest()


def write(path, data):
    with Path(path).open('x') as stream: json.dump(data, stream, indent=2, allow_nan=False); stream.write('\n')


def admitted(path):
    p = json.loads(Path(path).read_text())
    assert p['schema'] == 'sft31_centered_TC_operation_plan_v1' and p['dispatch_allowed'] is True
    assert sha(p['preparation']) == p['preparation_sha256']
    original = json.loads(Path(p['preparation']).read_text())
    for name in FIELDS: assert p[name] == original[name], name
    assert p['target'] in (
        {'physical_GPU':1,'UUID':'GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67','GPU_capability':[12,0]},
        {'physical_GPU':4,'UUID':'GPU-7cd4029c-4d25-a4fb-f511-553261bcb77c','GPU_capability':[8,9]})
    assert p['case']['tokens'] == 2047 and p['cohort']['query_heads'] == list(range(8,16))
    assert p['cohort']['KV_head'] == 1 and p['cohort']['reverse_head_gangs'] == [[12,13,14,15],[8,9,10,11]]
    assert p['arms'] == list(ARMS) and p['repeats'] == 2
    assert p['budget'] == {'CPU_threads':2,'host_RAM_GiB':8,'GPU_memory_MiB':4096,
        'allocator_reserved_GiB':3.5,'worker_seconds':170,'external_seconds':180,'performance_comparison':False}
    for name,digest in original['source_sha256'].items(): assert p['source_sha256'][name] == digest
    assert p['source_sha256'][str(Path(__file__).resolve())] == sha(__file__)
    for inventory in ('source_sha256','fixture_sha256','reference_sha256'):
        for name,digest in p[inventory].items(): assert sha(name) == digest, name
    a=p['reference_admission']; assert sha(a['path']) == a['sha256']
    r=json.loads(Path(a['path']).read_text())
    assert r['reference_conditional_checks_pass'] is True and r['complete_VJP_qualified'] is False
    assert r['reference_global_RMS'] == p['reference_global_RMS']
    return p


def explicit_control(torch, query, key, value, incoming):
    """Streaming F32 control; normalized ideal-softmax contract, not native SDPA."""
    t=query.shape[1]; k=key.float(); v=value.float(); q=query.float(); go=incoming.float()
    gq=torch.empty_like(query); gk=torch.zeros_like(q); gv=torch.zeros_like(q)
    keys=torch.arange(t,device=q.device)
    for first in range(0,t,32):
        last=min(first+32,t); rows=torch.arange(first,last,device=q.device)
        score=q[:,first:last] @ k.T
        score.masked_fill_(keys[None,:] > rows[:,None],float('-inf'))
        p=torch.softmax(score,-1); p=p/p.sum(-1,keepdim=True)
        dp=go[:,first:last] @ v.T; delta=(p*dp).sum(-1,keepdim=True)
        ds=p*(dp-delta)
        gq[:,first:last]=(ds @ k).to(torch.bfloat16)
        gk.add_(ds.transpose(-2,-1) @ q[:,first:last])
        gv.add_(p.transpose(-2,-1) @ go[:,first:last])
    return gq,gk,gv


def artifact(compiled, directory, gang):
    directory.mkdir(exist_ok=True); result=[]
    for i,kernel in enumerate(compiled):
        asm={}
        for kind,data in kernel.asm.items():
            if isinstance(data,(str,bytes)):
                path=directory/f'gang{gang}-{i}.{kind}'
                path.write_bytes(data.encode() if isinstance(data,str) else data)
                asm[kind]={'path':str(path),'sha256':sha(path),'bytes':path.stat().st_size}
        ptx=kernel.asm.get('ptx','')
        mma=[line.strip() for line in ptx.splitlines() if 'mma' in line and 'bf16' in line]
        result.append({'gang':gang,'kernel':i,'name':getattr(kernel,'name',None),
            'shared_memory_bytes':kernel.metadata.shared,'registers':kernel.n_regs,
            'asm':asm,'BF16_MMA_instructions':mma,'PTX_atomic_instructions':
            [line.strip() for line in ptx.splitlines() if line.strip().startswith(('atom.','red.'))]})
    return result


def run(args,plan):
    start=time.monotonic(); signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(RuntimeError('Centered TC170s')))
    signal.setitimer(signal.ITIMER_REAL,170)
    assert os.environ['CUDA_VISIBLE_DEVICES'] == plan['target']['UUID'] and os.environ['CUBLAS_WORKSPACE_CONFIG'] == ':4096:8'
    assert len(os.sched_getaffinity(0)) == 2
    from e2b_actor_density_v1 import inherited_leases
    leases=inherited_leases((plan['target']['physical_GPU'],))
    assert not args.output.exists(); args.output.mkdir(parents=True); snapshots=args.output/'sources'; snapshots.mkdir()
    source_map={}
    for n,d in plan['source_sha256'].items():
        path=snapshots/d
        if not path.exists(): shutil.copyfile(n,path)
        assert sha(path)==d; source_map[n]={'snapshot':str(path),'sha256':d}
    shutil.copyfile(args.plan,args.output/'executed-plan.json')
    os.environ['TRITON_CACHE_DIR']=str(args.output/'triton-cache')
    import torch
    import triton
    from safetensors import safe_open
    from safetensors.torch import save_file
    from sft31_deterministic_attention_resume_20261008 import restore_layout
    torch.set_num_threads(2); torch.set_num_interop_threads(1)
    assert torch.version.git_version == 'cf30153c4c131c8164ee7798e5022d810682e2cb'
    props=torch.cuda.get_device_properties(0)
    assert torch.cuda.device_count()==1 and list(torch.cuda.get_device_capability(0))==plan['target']['GPU_capability']
    actual_uuid=str(props.uuid)
    assert actual_uuid.removeprefix('GPU-').lower()==plan['target']['UUID'].removeprefix('GPU-').lower()
    torch.cuda.set_per_process_memory_fraction(3.5*2**30/props.total_memory)
    old=(torch.are_deterministic_algorithms_enabled(),torch.is_deterministic_algorithms_warn_only_enabled(),
         torch.backends.cuda.matmul.allow_tf32,torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction)
    torch.use_deterministic_algorithms(True,warn_only=False); torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    try:
        case=plan['case']; meta=json.loads(Path(case['metadata']).read_text())
        assert meta['configuration']==case['actual_configuration']
        assert meta['configuration']['window'] is None and meta['configuration']['scaling']==1.
        input_witness={}; tensors={}
        with safe_open(case['arrays'],framework='pt',device='cpu') as f:
            for n in ('Q','K','V','gO'):
                cpu=f.get_tensor('attention.'+n); layout=case['actual_operand_layouts'][n]
                assert list(cpu.shape)==layout['shape'] and str(cpu.dtype)==layout['dtype']
                device=restore_layout(torch,cpu,layout,'cuda:0')
                original=hashlib.sha256(cpu.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
                restored=hashlib.sha256(device.cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
                assert original==restored
                input_witness[n]={'shape':list(device.shape),'stride':list(device.stride()),'storage_offset':device.storage_offset(),
                    'represented_bytes_sha256':original,'restored_bytes_exact':True}
                tensors[n]=device
        q=tensors['Q'][0,8:16]; k=tensors['K'][0,1]; v=tensors['V'][0,1]
        go=tensors['gO'][0,:,8:16].transpose(0,1)
        spec=importlib.util.spec_from_file_location('_centered_TC',HERE/'sft31_centered_tc_kernel_resume_20261008.py')
        candidate=importlib.util.module_from_spec(spec); spec.loader.exec_module(candidate)
        stages=[]
        for repeat in range(2):
            exported={}; gangs=[]; compiled=[]
            for arm in ARMS:
                shared_k=torch.zeros((2047,512),dtype=torch.float32); shared_v=torch.zeros_like(shared_k)
                q_results={}
                for gang,heads in enumerate(plan['cohort']['reverse_head_gangs']):
                    index=heads[0]-8; qq=q[index:index+4]; gg=go[index:index+4]
                    if arm==ARMS[0]:
                        local=explicit_control(torch,qq,k,v,gg); info=None
                    else:
                        local,info=candidate.backward_group(qq,k,v,gg)
                        assert info['partial_workspace_bytes']==plan['workspace']['private_gK_gV_partial_bytes']
                        if repeat==0: compiled.extend(artifact(info['compiled'],args.output/'compiled',gang))
                        for j,name in enumerate(('row_max','denominator','centered_delta')):
                            exported[f'gang{gang}_{name}_F32']=info['statistics'][j].cpu().contiguous()
                        gangs.append({'repeat':repeat,'gang':gang,'heads':heads,'partial_workspace_bytes':info['partial_workspace_bytes'],
                            'packing':info['packing']})
                    q_results[index]=local[0].cpu().contiguous()
                    # Original zero-F32 CPU reverse-gang shared reduction and final CPU BF16 boundary.
                    for destination,partials in ((shared_k,local[1]),(shared_v,local[2])):
                        reduced=torch.zeros_like(partials[0])
                        for head in range(4): reduced.add_(partials[head])
                        destination.add_(reduced.cpu())
                    del local,info
                exported[arm+'_gQ']=torch.cat([q_results[i] for i in (0,4)]).unsqueeze(0)
                exported[arm+'_gK']=shared_k.to(torch.bfloat16).reshape(1,1,2047,512)
                exported[arm+'_gV']=shared_v.to(torch.bfloat16).reshape(1,1,2047,512)
                assert bool((exported[arm+'_gQ'][:,:,0]==0).all())
            assert all(bool(torch.isfinite(t).all()) for t in exported.values())
            proof=args.output/f'centered-repeat{repeat}.safetensors'; save_file(exported,str(proof))
            stages.append({'repeat':repeat,'proof':str(proof),'proof_sha256':sha(proof),'finite':True,'singleton_gQ_zero':True,
                'gangs':gangs,'compiled':compiled,'tensor_metadata':{n:{'shape':list(t.shape),'dtype':str(t.dtype),
                 'bytes_sha256':hashlib.sha256(t.view(torch.uint8).numpy().tobytes()).hexdigest()} for n,t in exported.items()}})
            del exported
    finally:
        torch.use_deterministic_algorithms(old[0],warn_only=old[1]); torch.backends.cuda.matmul.allow_tf32=old[2]
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=old[3]
    torch.cuda.synchronize()
    runtime={'schema':'sft31_centered_TC_operation_result_v1','status':'completed','plan_sha256':sha(args.plan),
        'worker_sha256':sha(__file__),'kernel_sha256':plan['source_sha256'][str(HERE/'sft31_centered_tc_kernel_resume_20261008.py')],
        'target':plan['target'],'actual_UUID':actual_uuid,'CPU_affinity':sorted(os.sched_getaffinity(0)),
        'Torch_threads':torch.get_num_threads(),'Torch_interop_threads':torch.get_num_interop_threads(),
        'inherited_leases':leases,'source_snapshots':source_map,'inputs':input_witness,'cohort':plan['cohort'],
        'algorithm':plan['algorithm'],'stages':stages,'Torch_version':str(torch.__version__),'Triton_version':triton.__version__,
        'wall_seconds':time.monotonic()-start,'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        'max_allocator_reserved_bytes':torch.cuda.max_memory_reserved(0),'max_allocator_allocated_bytes':torch.cuda.max_memory_allocated(0),
        'flags_restored':(torch.are_deterministic_algorithms_enabled(),torch.is_deterministic_algorithms_warn_only_enabled(),
            torch.backends.cuda.matmul.allow_tf32,torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction)==old,
        'actual_native_SDPA_or_CUTLASS_instructions_observed':False,'complete_VJP_qualified':False,
        'training_quality':'UNMEASURED','performance_comparison':False,'promotion':False}
    assert runtime['wall_seconds']<=170 and runtime['peak_RSS_bytes']<=8*2**30 and runtime['max_allocator_reserved_bytes']<=3.5*2**30
    write(args.output/'centered-tc.json',runtime); signal.setitimer(signal.ITIMER_REAL,0)
    print(json.dumps({'status':'completed','complete_VJP_qualified':False}))


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--plan',type=Path); p.add_argument('--output',type=Path)
    p.add_argument('--run',action='store_true'); a=p.parse_args()
    if not a.run:
        print(json.dumps({'dispatch_allowed':False,'Torch_imported':'torch' in sys.modules,'arrays_read':False})); return
    assert a.plan and a.output; run(a,admitted(a.plan))


if __name__=='__main__': main()
