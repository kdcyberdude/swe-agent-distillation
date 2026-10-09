"""Default-off generated-shape native/tiled/F64 attention operation; no recipe claim."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import time

HERE=Path(__file__).resolve().parent
UUID='GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67'
KERNEL=HERE/'e2b_query_tiled_attention_resume_20261008.py'
CASES=[['local513',513,256,512],['local1025',1025,256,512],
       ['global513',513,512,None],['global1025',1025,512,None]]
POLICY={'coordinate_BF16_ULP':1.5,'coordinate_full_case_RMS_allowance':1e-6,
        'each_row_RMSE_over_reference_row_RMS':.0045,'exact_zero_row_budget':0.,
        'query_tile':512,'CPU_threads':1,'host_RAM_GiB':16,'GPU_added_cap_MiB':4096,
        'allocator_GiB':3.5,'worker_seconds':110,'queue_seconds':120,
        'generated_BF16_operand_scale':.125,'seed_base':731800,
        'complete_13187_or_GRPO_numerical_qualification':False}


def require(ok,message):
    if not ok:raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def write(path,value):
    with Path(path).open('x') as stream:json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')


def admit(plan,environment,affinity):
    require(plan['dispatch_allowed'] is True and plan['default_off'] is False
            and plan['worker_sha256']==sha(__file__) and plan['kernel_sha256']==sha(KERNEL)
            and plan['cases']==CASES and plan['policy']==POLICY,'Exact explicit operation/source/policy admission required')
    require(plan['physical_GPU']==1 and plan['UUID']==UUID and environment.get('CUDA_VISIBLE_DEVICES')==UUID
            and len(affinity)==1,'One SM120 GPU1/oneCPU operation required')
    for path,digest in plan['source_sha256'].items():require(sha(path)==digest,'Operation source changed:'+path)


def run(plan_path,output):
    began=time.monotonic()
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Tiled operation110s')))
    signal.setitimer(signal.ITIMER_REAL,110)
    plan=json.loads(plan_path.read_text());admit(plan,os.environ,os.sched_getaffinity(0))
    require(not output.exists(),'Fresh operation output required');output.mkdir()
    write(output/'executed-plan.json',plan)
    from e2b_actor_density_v1 import inherited_leases,LAB,sample
    from e2b_owner_snapshot_v2 import check_owners
    leases=inherited_leases((1,));baseline=sample(LAB)
    require(all(row['type']=='G' for row in baseline['gpus'][1]['owners']),'Foreign GPU1 compute before operation')
    baseline_used=baseline['gpus'][1]['memory_mib']
    def gate():
        snapshot,_=check_owners(os.getpid(),(1,),baseline,output,graphics_exception=plan.get('graphics_session'))
        require(snapshot['gpus'][1]['memory_mib']-baseline_used<=4096,'Actual GPU1 added cap exceeded')
        require(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<=16*2**30,'Operation host RAM cap exceeded')
        require(time.monotonic()-began<=110,'Whole operation cost cap exceeded')
        return snapshot
    import torch
    from safetensors.torch import save_file
    from types import SimpleNamespace
    from transformers.models.gemma4.modeling_gemma4 import repeat_kv
    import e2b_attention_candidate_v2_integration as native
    import e2b_query_tiled_attention_resume_20261008 as tiled
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    require(torch.version.git_version=='cf30153c4c131c8164ee7798e5022d810682e2cb'
            and torch.cuda.device_count()==1 and torch.cuda.get_device_capability(0)==(12,0),
            'Pinned Torch/one actual SM120 required')
    properties=torch.cuda.get_device_properties(0)
    torch.cuda.set_per_process_memory_fraction(3.5*2**30/properties.total_memory)
    flags=[(torch.backends.cuda.matmul,'allow_tf32'),(torch.backends.cudnn,'allow_tf32'),
           (torch.backends.cuda.matmul,'allow_fp16_reduced_precision_reduction'),
           (torch.backends.cuda.matmul,'allow_bf16_reduced_precision_reduction')]
    previous=[getattr(owner,name) for owner,name in flags];previous_calls=native._active_calls
    stages=[]
    try:
        for owner,name in flags:setattr(owner,name,False)
        for case_index,(name,tokens,dim,window) in enumerate(CASES):
            generator=torch.Generator(device='cuda').manual_seed(POLICY['seed_base']+case_index)
            def represented(shape):return (torch.randn(shape,generator=generator,device='cuda',dtype=torch.float32)*.125).to(torch.bfloat16)
            q=represented((1,8,tokens,dim));k=represented((1,1,tokens,dim));v=represented((1,1,tokens,dim))
            incoming=represented((1,tokens,8,dim))
            rows=torch.arange(tokens,device='cuda')[:,None];cols=torch.arange(tokens,device='cuda')[None,:]
            allowed=cols<=rows
            if window is not None:allowed=allowed&((rows-cols)<window)
            mask=torch.where(allowed,0.,torch.finfo(torch.bfloat16).min).to(torch.bfloat16)[None,None,:,:]
            tensors={key:value.detach().contiguous().cpu() for key,value in
                     [('input.Q',q),('input.K',k),('input.V',v),('input.gY',incoming),('input.mask',mask)]}
            arm_ledgers={}
            for arm,function in [('native',native.attention_forward),('candidate',tiled.attention_forward),('candidate_repeat',tiled.attention_forward)]:
                leaves=[x.detach().requires_grad_() for x in (q,k,v)];native._active_calls=[]
                y,_=function(SimpleNamespace(num_key_value_groups=8,layer_idx=0),*leaves,mask,
                             dropout=0.,scaling=1.,softcap=None,sliding_window=window)
                gradients=torch.autograd.grad(y,leaves,grad_outputs=incoming)
                for key,value in zip(('Y','gQ','gK','gV'),(y,*gradients)):
                    require(value.dtype==torch.bfloat16 and bool(torch.isfinite(value).all()),'Native/candidate output or local gradient nonfinite')
                    tensors[arm+'.'+key]=value.detach().contiguous().cpu()
                arm_ledgers[arm]=native._active_calls;del leaves,y,gradients
                torch.cuda.synchronize();gate()
            leaves=[x.double().detach().requires_grad_() for x in (q,k,v)]
            # Same represented operands and incoming; full original key set and ideal softmax derivative.
            scores=torch.matmul(leaves[0],repeat_kv(leaves[1],8).transpose(2,3))+mask.double()
            probabilities=torch.softmax(scores,dim=-1)
            y=torch.matmul(probabilities,repeat_kv(leaves[2],8)).transpose(1,2).contiguous()
            gradients=torch.autograd.grad(y,leaves,grad_outputs=incoming.double())
            for key,value in zip(('Y','gQ','gK','gV'),(y,*gradients)):
                require(value.dtype==torch.float64 and bool(torch.isfinite(value).all()),'Full F64 reference nonfinite')
                tensors['reference64.'+key]=value.detach().contiguous().cpu()
            proof=output/(name+'.safetensors');save_file(tensors,str(proof))
            metadata={key:{'shape':list(value.shape),'dtype':'F64' if value.dtype==torch.float64 else 'BF16',
                'payload_sha256':hashlib.sha256(value.view(torch.uint8).numpy().tobytes()).hexdigest()}
                for key,value in tensors.items()}
            del leaves,scores,probabilities,y,gradients,q,k,v,incoming,mask,tensors,rows,cols,allowed
            torch.cuda.synchronize();gate()
            stages.append({'case':name,'tokens':tokens,'head_dim':dim,'window':window,
                'seed':POLICY['seed_base']+case_index,'generated_inputs_not_model_capture':True,
                'proof':{'path':str(proof),'sha256':sha(proof)},'tensors':metadata,'arm_call_ledgers':arm_ledgers,
                'same_represented_inputs_and_incoming_all_arms':True,'reference_arithmetic':'F64_full_row_QK_softmax_AV_autograd_shared_GQA8'})
        final=gate()
        result={'schema':'e2b_query_tiled_attention_operation_v1','completed':True,'worker_sha256':sha(__file__),
            'kernel_sha256':sha(KERNEL),'plan_sha256':sha(plan_path),'physical_GPU':1,'UUID':UUID,'capability':[12,0],
            'CPU_affinity':sorted(os.sched_getaffinity(0)),'torch_threads':1,'Torch_git':torch.version.git_version,
            'CUDA_version':torch.version.cuda,'precision_flags_all_false':all(not getattr(owner,name) for owner,name in flags),
            'inherited_leases':list(leases),'baseline_GPU_used_MiB':baseline_used,'final_GPU_used_MiB':final['gpus'][1]['memory_mib'],
            'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved(),
            'worker_seconds':time.monotonic()-began,'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            'cases':stages,'operation_numerical_verdict_requires_independent_CPU_readout':True,
            'controlled_performance_or_full13187_or_GRPO_or_quality_qualified':False,'automatic_promotion':False}
        write(output/'tiled-attention-operation.json',result)
    finally:
        native._active_calls=previous_calls
        for (owner,name),value in zip(flags,previous):setattr(owner,name,value)
        signal.setitimer(signal.ITIMER_REAL,0)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true')
    parser.add_argument('--plan',type=Path);parser.add_argument('--output',type=Path);args=parser.parse_args()
    if not args.run:print(json.dumps({'dispatch_allowed':False,'framework_GPU_HTTP_calls':0}));return
    require(args.plan and args.output,'Explicit exact plan/output required');run(args.plan,args.output)


if __name__=='__main__':main()
