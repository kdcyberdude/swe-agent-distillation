"""Two large-SFT MLP forward geometries on GPU0 with existing native kernels.

Actual layer20 checkpoint weights, seeded BF16 input proxies and all six
natural tail sizes. No captured forward activations or model gain is claimed.
"""
import argparse,gc,hashlib,json,math,os,resource,signal,statistics,time
from pathlib import Path
try:
    from . import large_sft_fresh_GPU0_Marlin_launch as launch
except ImportError:
    import large_sft_fresh_GPU0_Marlin_launch as launch
ROWS=launch.ROWS;MODES=(0,1,2)
POLICY=dict(relative_L2_max=.005,representation_excess_over_RMS_max=.02,significant_outlier_count=0)


def sha(path):
    with Path(path).open('rb') as file:return hashlib.file_digest(file,'sha256').hexdigest()


def read(path):return json.loads(Path(path).read_text())


def accurate(value):
    return value['finite'] and all(isinstance(value[key],(int,float)) and math.isfinite(value[key]) for key in ('relative_L2','max_representation_excess_over_RMS')) and value['relative_L2']<=.005 and value['max_representation_excess_over_RMS']<=.02 and value['significant_outlier_count']==0


def summarize(cases):
    assert len(cases)==14 and {(row['name'],row['rows']) for row in cases}=={(name,m) for name in ('gate_up','down') for m in ROWS}
    for row in cases:
        assert set(row['checks'])==set(row['timing'])==set(row['semantic'])=={'0','1','2'} and row['native_public_ABI_all_words_exact']
        for record in row['timing'].values():
            assert len(record['seconds'])==5 and all(math.isfinite(v) and v>0 for v in record['seconds'])
            assert record['median_seconds']==statistics.median(record['seconds'])
    native_ok=all(accurate(row['checks']['0']) and row['semantic']['0'] for row in cases)
    full=[row for row in cases if row['rows']==1024];tails=[row for row in cases if row['rows']!=1024]
    control=sum(row['timing']['0']['median_seconds'] for row in full);modes=[]
    for mode in (1,2):
        key=str(mode);candidate=sum(row['timing'][key]['median_seconds'] for row in full)
        worst=max(row['timing'][key]['median_seconds']/row['timing']['0']['median_seconds'] for row in full)
        gain=12*186*(control-candidate)
        tail_delta=12*sum(row['timing']['0']['median_seconds']-row['timing'][key]['median_seconds'] for row in tails)
        qualified=native_ok and all(accurate(row['checks'][key]) and row['semantic'][key] for row in cases)
        modes.append(dict(mode=mode,all_proxy_FP64_zero_basis_and_tails_passed=qualified,speedup=control/candidate,
            worst_full_case_cost_ratio=worst,conditional_first_forward_full_packet_seconds_saved=gain,
            conditional_tail_seconds_delta=tail_delta,conditional_gain_after_tail_penalty=gain+min(0.,tail_delta),
            shortlisted=qualified and control/candidate>=1.05 and worst<=1.05 and gain+min(0.,tail_delta)>1.))
    return dict(native_fixed_FP64_and_semantic_passed=native_ok,modes=modes,passed=any(row['shortlisted'] for row in modes),
        actual_model_inputs_checked=False,model_integration_admitted=False,model_loop_gain_proven=False,MFU_qualified=False,training_quality_qualified=False)


def timings(torch,operations):
    for operation in operations.values():operation()
    torch.cuda.synchronize(0);samples={key:[] for key in operations};keys=list(operations)
    for repetition in range(5):
        order=keys[repetition%len(keys):]+keys[:repetition%len(keys)]
        if repetition%2:order.reverse()
        for key in order:
            first=torch.cuda.Event(enable_timing=True);last=torch.cuda.Event(enable_timing=True)
            first.record()
            for _ in range(8):operations[key]()
            last.record();last.synchronize();samples[key].append(first.elapsed_time(last)/8000)
    return {key:dict(seconds=values,median_seconds=statistics.median(values)) for key,values in samples.items()}


def validate(plan):
    assert plan['physical_gpu']==0 and plan['rows']==list(ROWS) and plan['modes']==list(MODES) and plan['policy']==POLICY
    assert plan['updates']==0 and plan['worker_seconds']==220 and plan['GPU_cap_bytes']==8*2**30 and plan['host_bound_GiB']==8
    assert plan['minimum_speedup']==1.05 and plan['maximum_full_case_cost_ratio']==1.05 and plan['conditional_gain_min_seconds']==1.
    for path,digest in plan['source_sha256'].items():assert sha(path)==digest,path
    build=read(plan['build']['path']);assert sha(plan['build']['path'])==plan['build']['sha256'] and build['passed'] and not build['CUDA_initialized']
    assert sha(plan['adapter_library'])==build['adapter_sha256'] and sha(plan['vllm_library'])==build['native_library_sha256']
    stamp=Path(plan['checkpoint_identity']['path']).stat();assert [stamp.st_dev,stamp.st_ino,stamp.st_size,stamp.st_mtime_ns]==plan['checkpoint_identity']['stat']
    return plan


def run(plan,output):
    validate(plan)
    from gpu_queue import UUIDS
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',')==[UUIDS[index] for index in range(6)]
    assert os.environ['CUBLAS_WORKSPACE_CONFIG']==':4096:8'
    os.environ['CUDA_VISIBLE_DEVICES']=UUIDS[0]
    import torch
    from safetensors import safe_open
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.quantization.utils import marlin_utils as marlin
    from vllm.scalar_type import scalar_types
    try:
        from . import large_sft_run as base,large_sft_rmsnorm_oracle as metrics
    except ImportError:
        import large_sft_run as base,large_sft_rmsnorm_oracle as metrics
    assert not torch.cuda.is_initialized();torch.set_num_threads(2);torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True);torch.utils.deterministic.fill_uninitialized_memory=False
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
    torch.cuda.set_device(0);props=torch.cuda.get_device_properties(0)
    assert props.multi_processor_count==170 and str(props.uuid).lower().removeprefix('gpu-')==UUIDS[0].lower().removeprefix('gpu-')
    torch.cuda.set_per_process_memory_fraction(plan['GPU_cap_bytes']/props.total_memory)
    adapter=launch.Adapter(plan['adapter_library'],plan['vllm_library']);raw=base.load(base.RESEARCH/'sft31_w4_input_vjp_v1.py','large_SFT_forward_proxy_decode')
    output=Path(output);output.mkdir(parents=True,exist_ok=False);began=time.monotonic()
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('220s native Marlin forward screen')));signal.alarm(220)
    report=dict(complete=False,passed=False,cases=[],policy=POLICY,physical_gpu=0,source_sha256=plan['source_sha256'],
        actual_model_inputs_checked=False,actual_SFT_FLOPs_credited=0,updates=0,model_integration_admitted=False,MFU_qualified=False,training_quality_qualified=False,scope=__doc__)
    def publish():
        report.update(seconds=time.monotonic()-began,peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved(),peak_host_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
        assert report['peak_GPU_reserved_bytes']<=8*2**30 and report['peak_host_RSS_bytes']<=8*2**30
        (output/'result.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    try:
        for index,(name,kinds) in enumerate((('gate_up',('gate','up')),('down',('down',)))):
            stems=[f'model.language_model.layers.20.mlp.{kind}_proj' for kind in kinds]
            with safe_open(plan['checkpoint_identity']['path'],framework='pt',device='cpu') as reader:
                q=torch.cat([reader.get_tensor(stem+'.weight_packed') for stem in stems]).cuda()
                s=torch.cat([reader.get_tensor(stem+'.weight_scale') for stem in stems]).cuda()
            weight=raw.decode_weight(q,s);n,k=weight.shape;assert (n,k) in launch.SHAPES
            packed=ops.gptq_marlin_repack(q.T.contiguous(),size_k=k,size_n=n,num_bits=4,is_a_8bit=False)
            scales=marlin.marlin_permute_scales(s.T.contiguous(),size_k=k,size_n=n,group_size=32,is_a_8bit=False);del q,s
            locks=marlin.marlin_make_workspace_new(torch.device('cuda',0),max_blocks_per_sm=4)
            temporary=torch.empty(170*64*512,device='cuda',dtype=torch.float32)
            for m in ROWS:
                values=(torch.randn((m,k),generator=torch.Generator().manual_seed(730+index+m),dtype=torch.bfloat16)*.01).cuda()
                target=torch.empty((m,n),device='cuda',dtype=torch.bfloat16)
                operations={str(mode):(lambda mode=mode:adapter.run(torch,values,packed,scales,locks,target,temporary,170,mode)) for mode in MODES}
                native=ops.marlin_gemm(values,None,packed,None,scales,None,None,None,locks,scalar_types.uint4b8,m,n,k,use_atomic_add=False,use_fp32_reduce=True,is_zp_float=False)
                assert torch.equal(operations['0']().view(torch.int16),native.view(torch.int16)),'Native170 ABI changed public output'
                reference=values.double()@weight.double().T
                checks={key:metrics.metric(torch,operation(),reference) for key,operation in operations.items()}
                differences={key:int((operation().view(torch.int16)!=native.view(torch.int16)).sum()) for key,operation in operations.items()}
                del native,reference
                saved=values.clone();values.zero_();values[0,0]=1;values[1,k-1]=-1;semantic={}
                for key,operation in operations.items():
                    actual=operation();semantic[key]=bool(torch.equal(actual[0],weight[:,0]) and torch.equal(actual[1],-weight[:,-1]) and not bool(actual[2:].count_nonzero()))
                del actual;values.copy_(saved);del saved
                report['cases'].append(dict(name=name,rows=m,shape=[m,n,k],seeded_input_proxy=True,native_public_ABI_all_words_exact=True,
                    checks=checks,different_native_BF16_words=differences,semantic=semantic,timing=timings(torch,operations)))
                publish();del operations,values,target
                gc.collect();torch.cuda.empty_cache()
            del weight,packed,scales,locks,temporary
            gc.collect();torch.cuda.empty_cache()
        report.update(complete=True,**summarize(report['cases']));publish()
    except BaseException as error:
        report['error']=f'{type(error).__name__}: {error}';publish();raise
    finally:signal.alarm(0)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    run(read(args.plan),args.output)
