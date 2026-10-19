"""Actual GPU4 frozen VJPs: original full-coordinate FP64 gates and tile costs.

Native returns are recomputed from retained incoming values and unchanged
checkpoint weights. Tail tests use prefix slices, not retained model tails.
Standalone timing sums cannot establish a model-loop gain.
"""
import argparse
import gc
import json
import math
import os
from pathlib import Path
import resource
import signal
import statistics
import time

try:
    from . import large_sft_bf16_linear as mm
    from . import large_sft_dense_linear_probe as parent
    from . import large_sft_rmsnorm_oracle as metrics
except ImportError:
    import large_sft_bf16_linear as mm
    import large_sft_dense_linear_probe as parent
    import large_sft_rmsnorm_oracle as metrics

base=parent.base
TILES=((64,128,32),(128,128,64),(128,256,64))
TAILS=(334,357,396,398,413,468)
POLICY=parent.POLICY


def expected_stems():
    return {f'model.language_model.layers.{i}.mlp.{kind}_proj' for i in range(41,48) for kind in ('gate','up')}|{
        f'model.language_model.layers.{i}.self_attn.q_proj' for i in (41,47)}


def validate_cases(rows):
    assert len(rows)==16 and {row['descriptor']['stem'] for row in rows}==expected_stems()
    for row in rows:
        spec=row['descriptor'];n,k=spec['shape'];active=row['actual_compute']
        assert n==(16384 if '.self_attn.' in spec['stem'] else 21504) and k==5376
        assert row['shape']==[1024,n] and row['source_stride']==[n,1]
        assert row['represented_dtype']=='BF16' and row['finite'] and row['nonzero'] and not row['frozen_weights_exported']
        assert active['repetition']==0 and active['phase']=='B' and active['document']==0
        assert active['start']==30720 and active['end']==31744
    return rows


def validate_plan(plan):
    assert plan['physical_gpu']==4 and plan['worker_seconds']==220 and plan['GPU_cap_bytes']==8*2**30
    assert plan['host_bound_GiB']==8 and plan['updates']==0 and plan['policy']==POLICY
    assert plan['tiles']==[list(tile) for tile in TILES] and plan['tail_prefix_rows']==list(TAILS)
    assert set(TILES)<=set(mm.CONFIGS) and plan['minimum_speedup']==1.05 and plan['maximum_single_case_cost_ratio']==1.05
    for path,digest in plan['source_sha256'].items():assert base.sha(path)==digest,path
    for key in ('control_readout','case_report'):
        ref=plan[key];assert base.sha(ref['path'])==ref['sha256']
    proof=base.read(plan['control_readout']['path'])
    assert proof['passed'] and proof['all18_owned_gradient_payloads_exact'] and proof['canonical_endpoint_tensors_exact']==880
    assert plan['remaining_seconds_to50']==proof['measured_loop_seconds']/2-proof['useful_FLOPs_per_update']/(.5*1124.1e12)
    report=base.read(plan['case_report']['path']);assert report['rank']==4 and not report['selective_fast_VJP']
    rows=validate_cases(report['actual_GPU4_VJP_inputs']['cases'])
    for row in rows:
        assert base.sha(row['path'])==row['sha256']
        spec=row['descriptor'];stamp=Path(spec['path']).stat()
        assert [stamp.st_dev,stamp.st_ino,stamp.st_size,stamp.st_mtime_ns]==spec['checkpoint_stat']
    return rows


def metric_passed(metric):
    return bool(metric['finite'] and all(isinstance(metric[name],(int,float)) and math.isfinite(metric[name]) for name in ('relative_L2','max_representation_excess_over_RMS'))
        and metric['relative_L2']<=.005 and metric['max_representation_excess_over_RMS']<=.02 and metric['significant_outlier_count']==0)


def cost(timing):
    samples=timing['seconds'];assert len(samples)==5 and all(math.isfinite(v) and v>0 for v in samples)
    assert statistics.median(samples)==timing['median_seconds']
    return timing['median_seconds']


def summarize(rows,plan):
    assert len(rows)==16 and {row['stem'] for row in rows}==expected_stems()
    for row in rows:
        assert [item['tile'] for item in row['candidates']]==[list(tile) for tile in TILES]
    native_ok=all(metric_passed(row['native_FP64']) and row['native_zero_pass'] and
        [item['rows'] for item in row['native_tail_checks']]==list(TAILS) and
        all(metric_passed(item['FP64']) and item['zero_pass'] for item in row['native_tail_checks']) for row in rows)
    native_seconds=sum(cost(row['native_timing']) for row in rows);tiles=[]
    for tile in TILES:
        candidates=[next(item for item in row['candidates'] if item['tile']==list(tile)) for row in rows]
        arithmetic=native_ok and all(metric_passed(item['FP64']) and item['zero_pass'] and
            [tail['rows'] for tail in item['tail_checks']]==list(TAILS) and
            all(metric_passed(tail['FP64']) and tail['zero_pass'] for tail in item['tail_checks']) for item in candidates)
        candidate_seconds=sum(cost(item['timing']) for item in candidates)
        worst=max(cost(item['timing'])/cost(row['native_timing']) for row,item in zip(rows,candidates,strict=True))
        gain=186*(native_seconds-candidate_seconds)
        tail_delta=sum(cost(native['timing'])-cost(candidate['timing']) for row,item in zip(rows,candidates,strict=True)
            for native,candidate in zip(row['native_tail_checks'],item['tail_checks'],strict=True))
        adjusted=gain+min(0.,tail_delta)
        speed=native_seconds/candidate_seconds
        tiles.append(dict(tile=list(tile),all_full_and_tail_FP64_and_zero_passed=arithmetic,speedup=speed,
            worst_single_case_cost_ratio=worst,conditional_serialized_full_packet_seconds_saved=gain,
            measured_serialized_tail_seconds_delta=tail_delta,conditional_gain_after_tail_penalties=adjusted,
            shortlisted=arithmetic and speed>=plan['minimum_speedup'] and worst<=plan['maximum_single_case_cost_ratio'] and adjusted>plan['remaining_seconds_to50']))
    return dict(native_FP64_and_zero_all_passed=native_ok,tiles=tiles,passed=any(row['shortlisted'] for row in tiles),
        model_loop_gain_proven=False,conditional_timing_sum_is_hardware_bound=False,tail_timing_credit=0)


def json_safe(value):
    if isinstance(value,dict):return {key:json_safe(item) for key,item in value.items()}
    if isinstance(value,(tuple,list)):return [json_safe(item) for item in value]
    if isinstance(value,float) and not math.isfinite(value):return str(value)
    return value


def run(plan,output):
    cases=validate_plan(plan)
    from gpu_queue import UUIDS
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',')==[UUIDS[i] for i in range(6)]
    assert os.environ.get('CUBLAS_WORKSPACE_CONFIG')==':4096:8'
    os.environ['CUDA_VISIBLE_DEVICES']=UUIDS[4]
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('220second VJP screen')));signal.alarm(220)
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file
    assert not torch.cuda.is_initialized()
    torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    torch.cuda.set_device(0);props=torch.cuda.get_device_properties(0)
    assert str(props.uuid).lower().removeprefix('gpu-')==UUIDS[4].lower().removeprefix('gpu-')
    torch.cuda.set_per_process_memory_fraction(plan['GPU_cap_bytes']/props.total_memory)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
    decode=base.load(base.RESEARCH/'sft31_w4_input_vjp_v1.py','fresh_VJP_same_raw_decode')
    output=Path(output);output.mkdir(parents=True,exist_ok=False);started=time.monotonic()
    report=dict(schema='large_sft_fresh_VJP_screen_v1',complete=False,passed=False,cases=[],policy=POLICY,
        source_sha256=plan['source_sha256'],physical_gpu=4,all_captured_coordinates_FP64=True,
        native_returns_recomputed=True,original_returned_VJPs_retained=False,tail_values_are_prefix_representatives=True,
        input_and_weight_dtype='BF16',accumulation_dtype='FP32',updates=0,actual_SFT_FLOPs_credited=0,
        frozen_weights_exported=False,MFU_qualified=False,training_quality_qualified=False)
    def publish():
        report.update(seconds=time.monotonic()-started,peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved(),
            peak_host_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
        with (output/'result.json').open('w') as file:file.write(json.dumps(json_safe(report),indent=2,allow_nan=False)+'\n')
    publish()
    try:
        for capture in cases:
            spec=capture['descriptor'];stamp=Path(spec['path']).stat()
            assert [stamp.st_dev,stamp.st_ino,stamp.st_size,stamp.st_mtime_ns]==spec['checkpoint_stat']
            values=load_file(capture['path']);assert set(values)=={'incoming'}
            incoming=values['incoming'].cuda();assert incoming.dtype==torch.bfloat16 and list(incoming.stride())==capture['source_stride']
            with safe_open(spec['path'],framework='pt',device='cpu') as reader:
                packed=reader.get_tensor(spec['stem']+'.weight_packed').cuda();scales=reader.get_tensor(spec['stem']+'.weight_scale').cuda()
            weight=decode.decode_weight(packed,scales);assert list(weight.shape)==spec['shape'] and weight.dtype==torch.bfloat16
            reference=incoming.double()@weight.double();native=incoming@weight;zero_input=torch.zeros_like(incoming)
            row=dict(stem=spec['stem'],capture=capture,shape=list(incoming.shape),native_FP64=metrics.metric(torch,native,reference),
                native_zero_pass=not bool((zero_input@weight).count_nonzero()),native_tail_checks=[],candidates=[])
            for size in TAILS:
                value=incoming[:size]@weight
                row['native_tail_checks'].append(dict(rows=size,FP64=metrics.metric(torch,value,reference[:size]),
                    zero_pass=not bool((zero_input[:size]@weight).count_nonzero()),timing=parent.timed(torch,lambda:incoming[:size]@weight)))
                del value
            row['native_timing']=parent.timed(torch,lambda:incoming@weight)
            for tile in TILES:
                operation=lambda:mm.matmul(torch,incoming,weight,None,tile=tile)
                actual=operation();zero=mm.matmul(torch,zero_input,weight,None,tile=tile)
                item=dict(tile=list(tile),FP64=metrics.metric(torch,actual,reference),zero_pass=not bool(zero.count_nonzero()),tail_checks=[])
                del actual,zero
                for size in TAILS:
                    value=mm.matmul(torch,incoming[:size],weight,None,tile=tile)
                    zero=mm.matmul(torch,zero_input[:size],weight,None,tile=tile)
                    item['tail_checks'].append(dict(rows=size,FP64=metrics.metric(torch,value,reference[:size]),zero_pass=not bool(zero.count_nonzero()),
                        timing=parent.timed(torch,lambda:mm.matmul(torch,incoming[:size],weight,None,tile=tile))))
                    del value,zero
                item['timing']=parent.timed(torch,operation);row['candidates'].append(item)
            report['cases'].append(row);publish()
            del incoming,values,packed,scales,weight,reference,native,zero_input,operation
            gc.collect();torch.cuda.empty_cache()
        report.update(complete=True,**summarize(report['cases'],plan))
        assert torch.cuda.max_memory_reserved()<=plan['GPU_cap_bytes']
        assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<=8*2**30
    except BaseException as error:
        report['error']=dict(type=type(error).__name__,message=str(error));raise
    finally:signal.alarm(0);publish()


def closed(directory):
    directory=Path(directory);job,launch,receipt=(base.read(directory/name) for name in ('job.json','launch.json','receipt.json'))
    assert receipt['exit_code']==0 and receipt['reason']=='completed' and not receipt['timed_out']
    assert job['gpus']==launch['gpus']==receipt['gpus']==list(range(6))
    assert launch['job_sha256']==base.sha(directory/'job.json') and launch['source_sha256']==job['source_sha256']
    for path,digest in job['source_sha256'].items():assert base.sha(directory/'sources'/digest)==digest,path
    path=job['command'][job['command'].index('--plan')+1];plan=base.read(directory/'sources'/job['source_sha256'][path])
    report=base.read(directory/'worker/result.json');assert report['complete'] and report['source_sha256']==plan['source_sha256']
    reference=plan['case_report'];assert job['source_sha256'][reference['path']]==reference['sha256']
    original=base.read(directory/'sources'/reference['sha256'])['actual_GPU4_VJP_inputs']['cases']
    assert [row['capture'] for row in report['cases']]==original
    validate_cases([row['capture'] for row in report['cases']])
    assert report['policy']==plan['policy']==POLICY and report['physical_gpu']==4
    assert report['native_returns_recomputed'] and not report['original_returned_VJPs_retained'] and report['tail_values_are_prefix_representatives']
    assert report['all_captured_coordinates_FP64'] and report['updates']==0 and 0<report['peak_GPU_reserved_bytes']<=8*2**30
    assert report['actual_SFT_FLOPs_credited']==0 and report['frozen_weights_exported'] is False
    assert 0<report['peak_host_RSS_bytes']<=8*2**30
    assert report['input_and_weight_dtype']=='BF16' and report['accumulation_dtype']=='FP32'
    summary=summarize(report['cases'],plan)
    assert all(report[key]==value for key,value in summary.items())
    return dict(schema='large_sft_fresh_VJP_readout_v1',complete=True,**summary,
        job=dict(path=str(directory/'job.json'),sha256=base.sha(directory/'job.json')),
        result=dict(path=str(directory/'worker/result.json'),sha256=base.sha(directory/'worker/result.json')),
        policy=POLICY,MFU_qualified=False,training_quality_qualified=False,scope=__doc__)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--mode',choices=('run','readout'),default='run')
    parser.add_argument('--plan',type=Path);parser.add_argument('--closed',type=Path);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    if args.mode=='run':run(base.read(args.plan),args.output)
    else:
        with args.output.open('x') as file:file.write(json.dumps(closed(args.closed),indent=2,allow_nan=False)+'\n')
