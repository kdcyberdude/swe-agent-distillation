"""Fresh fixed-FP64/timing screen of seven BF16 GEMM launch choices.

Five retained actual incoming gradients and their repeated1024-row geometry
proxies are operation evidence. They earn no new training or useful-token MFU.
"""
import argparse
import gc
import json
import os
from pathlib import Path
import signal
import statistics
import time

try:
    from . import large_sft_BF16_VJP_tiles as candidate
    from . import large_sft_dense_linear_probe as parent
except ImportError:
    import large_sft_BF16_VJP_tiles as candidate
    import large_sft_dense_linear_probe as parent

base=parent.base


def passed(check):
    return check['finite'] and check['relative_L2']<=.005 and check['max_representation_excess_over_RMS']<=.02 and check['significant_outlier_count']==0


def run(plan,output):
    assert plan['policy']==parent.POLICY and plan['physical_gpu'] in (2,5)
    assert plan['configs']==[list(v) for v in candidate.CONFIGS] and len(plan['captures'])==5
    for name,digest in plan['source_sha256'].items():assert base.sha(name)==digest,name
    from gpu_queue import UUIDS
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',')==[UUIDS[i] for i in range(6)]
    os.environ['CUDA_VISIBLE_DEVICES']=UUIDS[plan['physical_gpu']]
    assert os.environ.get('CUBLAS_WORKSPACE_CONFIG')==':4096:8'
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file
    import large_sft_rmsnorm_oracle as metrics
    torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.cuda.set_device(0)
    props=torch.cuda.get_device_properties(0)
    assert str(props.uuid).lower().removeprefix('gpu-')==UUIDS[plan['physical_gpu']].lower().removeprefix('gpu-')
    torch.cuda.set_per_process_memory_fraction(8*2**30/props.total_memory)
    torch.use_deterministic_algorithms(True);torch.utils.deterministic.fill_uninitialized_memory=False
    flags=torch.backends.cuda.matmul
    flags.allow_tf32=flags.allow_bf16_reduced_precision_reduction=flags.allow_fp16_reduced_precision_reduction=False
    decode=base.load(base.RESEARCH/'sft31_w4_input_vjp_v1.py','BF16_tiles_weight_decode')
    output.mkdir(parents=True,exist_ok=False);started=time.monotonic();rows=[];error=None
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('BF16 tile screen240second bound')));signal.alarm(240)
    def publish():
        base.write(output/'result.json',dict(schema='large_sft_BF16_VJP_tiles_screen_v1',cases=rows,complete=len(rows)==10,error=error,
            policy=plan['policy'],physical_gpu=plan['physical_gpu'],runtime_uuid=str(props.uuid),configs=plan['configs'],
            source_sha256=plan['source_sha256'],seconds=time.monotonic()-started,peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved(),
            all_cases_use_actual_retained_inputs_or_declared_geometry_proxies=True,deterministic_empty_fill=False,
            numerical_qualified=False,training_quality_qualified=False,MFU_qualified=False,scope=__doc__))
    try:
        for path in plan['captures']:
            capture=base.read(path);assert base.sha(capture['path'])==capture['sha256'];spec=capture['spec']
            stamp=Path(spec['path']).stat()
            assert [stamp.st_dev,stamp.st_ino,stamp.st_size,stamp.st_mtime_ns]==plan['current_checkpoint_stat']
            assert [stamp.st_ino,stamp.st_size,stamp.st_mtime_ns]==spec['checkpoint_stat'][1:]
            retained=load_file(capture['path']);actual=retained['incoming'].cuda();old=retained['native_gradient'].cuda()
            assert actual.dtype==old.dtype==torch.bfloat16 and actual.shape[0]<1024
            with safe_open(spec['path'],framework='pt',device='cpu') as reader:
                packed=reader.get_tensor(spec['stem']+'.weight_packed').cuda();scales=reader.get_tensor(spec['stem']+'.weight_scale').cuda()
            weight=decode.decode_weight(packed,scales);del packed,scales
            for geometry in ('actual','repeated1024'):
                incoming=actual if geometry=='actual' else actual.repeat((1024+actual.shape[0]-1)//actual.shape[0],1)[:1024].contiguous()
                original=old if geometry=='actual' else old.repeat((1024+old.shape[0]-1)//old.shape[0],1)[:1024].contiguous()
                reference=incoming.double()@weight.double();native=incoming@weight
                controls={name:metrics.metric(torch,value,reference) for name,value in (('captured_native',original),('current_native',native))}
                assert all(passed(v) for v in controls.values()),'Native/captured fixed FP64 control failed'
                del native
                candidates=[];calls={'native':lambda:incoming@weight}
                for index,config in enumerate(candidate.CONFIGS):
                    operation=candidate.operation(config);tile=config[:3]
                    def call(operation=operation,tile=tile):return operation(torch,incoming,weight,None,tile=tile)
                    value=call();check=metrics.metric(torch,value,reference)
                    zero=operation(torch,torch.zeros_like(incoming),weight,None,tile=tile)
                    zero_pass=not bool(zero.count_nonzero());del value,zero
                    candidates.append(dict(config_index=index,config=list(config),comparison_FP64=check,zero_incoming_pass=zero_pass,passed=passed(check) and zero_pass))
                    if candidates[-1]['passed']:calls[str(index)]=call
                del reference,original
                timings={name:[] for name in calls}
                # Warm kernels first, then alternate forward/reverse order.
                for call in calls.values():value=call();del value
                torch.cuda.synchronize()
                for repetition in range(5):
                    names=list(calls) if repetition%2==0 else list(reversed(calls))
                    for name in names:
                        first=torch.cuda.Event(enable_timing=True);last=torch.cuda.Event(enable_timing=True)
                        first.record()
                        for _ in range(8):value=calls[name]()
                        last.record();last.synchronize();del value
                        timings[name].append(first.elapsed_time(last)/8000)
                for c in candidates:
                    key=str(c['config_index'])
                    if key in timings:
                        c['seconds']=timings[key];c['median_seconds']=statistics.median(timings[key])
                        c['speedup_vs_native']=statistics.median(timings['native'])/c['median_seconds']
                        c['speedup_vs_current_tile']=statistics.median(timings['0'])/c['median_seconds'] if '0' in timings else None
                rows.append(dict(capture=path,capture_sha256=capture['sha256'],layer=spec['layer'],stem=spec['stem'],geometry=geometry,
                    original_shape=list(actual.shape),tested_shape=list(incoming.shape),all_captured_coordinates_checked=True,
                    native_checks=controls,native_seconds=timings['native'],candidates=candidates))
                publish();del incoming
            del actual,old,weight,retained,calls,candidates,call
            gc.collect();torch.cuda.empty_cache()
        assert len(rows)==10
    except BaseException as failure:
        error=dict(type=type(failure).__name__,message=str(failure));raise
    finally:
        signal.alarm(0);publish()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(base.read(args.plan),args.output)
