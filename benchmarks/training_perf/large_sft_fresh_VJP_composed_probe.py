"""GPU4 launch screen relative to the current two-card model dispatcher.

Use sixteen retained gate/up/global-Q and seven retained down-VJP operands.
The control already uses original64 on the former and Torch on the latter.
Choose one fixed launch per weight geometry, preserving original FP64 limits.
Serialized marginal costs do not establish a pipeline gain or hardware bound.
"""
import argparse
import gc
import json
import os
from pathlib import Path
import resource
import signal
import time

try:
    from . import large_sft_fresh_VJP_probe as parent
    from . import large_sft_fresh_GPU4_down_probe as down
    from . import large_sft_fresh_VJP_launch_configs as launches
except ImportError:
    import large_sft_fresh_VJP_probe as parent
    import large_sft_fresh_GPU4_down_probe as down
    import large_sft_fresh_VJP_launch_configs as launches

base=parent.base
TAILS=parent.TAILS
POLICY=parent.POLICY
GEOMETRIES={'21504x5376':14,'16384x5376':2,'5376x21504':7}
FIELDS=('actual_GPU4_VJP_inputs','actual_GPU4_down_VJP_inputs')


def geometry(case):return 'x'.join(map(str,case['descriptor']['shape']))


def control_name(case):return 'torch' if geometry(case)=='5376x21504' else 'original64_s3'


def validate_cases(rows):
    assert len(rows)==23 and len({row['descriptor']['stem'] for row in rows})==23
    parent.validate_cases([row for row in rows if geometry(row)!='5376x21504'])
    down.validate_cases([row for row in rows if geometry(row)=='5376x21504'])
    assert {key:sum(geometry(row)==key for row in rows) for key in GEOMETRIES}==GEOMETRIES
    return rows


def validate_plan(plan):
    assert plan['physical_gpu']==4 and plan['updates']==0 and plan['worker_seconds']==300
    assert plan['host_bound_GiB']==8 and plan['GPU_cap_bytes']==8*2**30 and plan['policy']==POLICY
    assert plan['configs']=={key:list(value) for key,value in launches.CONFIGS.items()} and plan['tail_prefix_rows']==list(TAILS)
    assert plan['minimum_speedup']==1.05 and plan['maximum_single_case_cost_ratio']==1.05
    for path,digest in plan['source_sha256'].items():assert base.sha(path)==digest,path
    control=plan['control_readout'];assert base.sha(control['path'])==control['sha256']
    proof=base.read(control['path']);assert proof['passed'] and proof['all_three_actual_updates_finite_and_identical_across_ranks']
    assert plan['remaining_seconds_to50']==proof['measured_loop_seconds']/2-proof['useful_FLOPs_per_update']/(.5*1124.1e12)
    rows=[]
    assert [record['field'] for record in plan['case_reports']]==list(FIELDS)
    for record in plan['case_reports']:
        reference=record['report'];assert base.sha(reference['path'])==reference['sha256']
        report=base.read(reference['path']);assert report['rank']==4
        capture=report[record['field']];assert capture['reset_warmup_only'] and not capture['measured_update_capture'] and not capture['frozen_weights_exported']
        rows.extend(capture['cases'])
    validate_cases(rows)
    for row in rows:
        assert base.sha(row['path'])==row['sha256'];spec=row['descriptor'];stamp=Path(spec['path']).stat()
        assert [stamp.st_dev,stamp.st_ino,stamp.st_size,stamp.st_mtime_ns]==spec['checkpoint_stat']
    return rows


def accurate(record):
    return (record.get('complete',True) and parent.metric_passed(record['FP64']) and record['zero_pass']
        and [row['rows'] for row in record['tail_checks']]==list(TAILS)
        and all(parent.metric_passed(row['FP64']) and row['zero_pass'] for row in record['tail_checks']))


def summarize(rows,plan):
    validate_cases([row['capture'] for row in rows])
    assert all(row['control_name']==control_name(row['capture']) and row['geometry']==geometry(row['capture']) for row in rows)
    assert all([record['config'] for record in row['candidates']]==list(launches.CONFIGS) for row in rows)
    baseline_ok=all(accurate(row['native_Torch']) and accurate(row['control']) for row in rows)
    selected=[]
    for shape,count in GEOMETRIES.items():
        members=[row for row in rows if row['geometry']==shape];assert len(members)==count
        control=sum(parent.cost(row['control']['timing']) for row in members)
        choices=[dict(config='current',eligible=baseline_ok,full_seconds=control,conditional_full_packet_gain=0.,tail_seconds_delta=0.,credited_conditional_gain=0.,worst_single_case_cost_ratio=1.)]
        for config in launches.CONFIGS:
            candidates=[next(item for item in row['candidates'] if item['config']==config) for row in members]
            valid=all(accurate(item) for item in candidates)
            if not valid:
                choices.append(dict(config=config,eligible=False,arithmetic_passed=False));continue
            seconds=sum(parent.cost(item['timing']) for item in candidates)
            worst=max(parent.cost(item['timing'])/parent.cost(row['control']['timing']) for row,item in zip(members,candidates,strict=True))
            delta=sum(parent.cost(a['timing'])-parent.cost(b['timing']) for row,item in zip(members,candidates,strict=True)
                for a,b in zip(row['control']['tail_checks'],item['tail_checks'],strict=True))
            gain=186*(control-seconds);adjusted=gain+min(0.,delta)
            choices.append(dict(config=config,eligible=baseline_ok and worst<=plan['maximum_single_case_cost_ratio'],arithmetic_passed=True,
                full_seconds=seconds,conditional_full_packet_gain=gain,tail_seconds_delta=delta,credited_conditional_gain=adjusted,worst_single_case_cost_ratio=worst))
        best=max((choice for choice in choices if choice['eligible']),key=lambda item:item['credited_conditional_gain'],default=choices[0])
        selected.append(dict(geometry=shape,cases=count,control_full_seconds=control,selected=best,choices=choices))
    current=sum(item['control_full_seconds'] for item in selected);candidate=sum(item['selected']['full_seconds'] for item in selected)
    gain=sum(item['selected']['credited_conditional_gain'] for item in selected)
    return dict(native_and_current_dispatcher_FP64_zero_all_passed=baseline_ok,geometries=selected,
        fixed_dispatch_by_geometry={item['geometry']:item['selected']['config'] for item in selected},
        current_dispatcher_full_seconds=current,candidate_full_seconds=candidate,aggregate_speedup=current/candidate,
        conditional_marginal_gain_after_tail_penalties=gain,tail_timing_credit=0,
        passed=baseline_ok and current/candidate>=plan['minimum_speedup'] and gain>plan['remaining_seconds_to50'],
        model_loop_gain_proven=False,conditional_timing_sum_is_hardware_bound=False)


def measure(torch,operation,incoming,reference,zero,*,timing):
    actual=operation(incoming);zero_result=operation(zero)
    result=dict(complete=True,FP64=parent.metrics.metric(torch,actual,reference),zero_pass=not bool(zero_result.count_nonzero()),tail_checks=[])
    del actual,zero_result
    if timing:result['timing']=parent.parent.timed(torch,lambda:operation(incoming))
    for size in TAILS:
        actual=operation(incoming[:size]);zero_result=operation(zero[:size])
        row=dict(rows=size,FP64=parent.metrics.metric(torch,actual,reference[:size]),zero_pass=not bool(zero_result.count_nonzero()))
        del actual,zero_result
        if timing:row['timing']=parent.parent.timed(torch,lambda:operation(incoming[:size]))
        result['tail_checks'].append(row)
    return result


def run(plan,output):
    cases=validate_plan(plan)
    from gpu_queue import UUIDS
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',')==[UUIDS[i] for i in range(6)] and os.environ.get('CUBLAS_WORKSPACE_CONFIG')==':4096:8'
    os.environ['CUDA_VISIBLE_DEVICES']=UUIDS[4]
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('300second composed VJP screen')));signal.alarm(300)
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file
    assert not torch.cuda.is_initialized()
    torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);torch.cuda.set_device(0)
    props=torch.cuda.get_device_properties(0);assert str(props.uuid).lower().removeprefix('gpu-')==UUIDS[4].lower().removeprefix('gpu-')
    torch.cuda.set_per_process_memory_fraction(plan['GPU_cap_bytes']/props.total_memory)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False;torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
    decode=base.load(base.RESEARCH/'sft31_w4_input_vjp_v1.py','composed_VJP_same_checkpoint_decode')
    output=Path(output);output.mkdir(parents=True,exist_ok=False);began=time.monotonic()
    report=dict(schema='large_sft_fresh_composed_VJP_screen_v1',complete=False,passed=False,cases=[],source_sha256=plan['source_sha256'],policy=POLICY,
        physical_gpu=4,updates=0,actual_SFT_FLOPs_credited=0,input_and_weight_dtype='BF16',accumulation_dtype='FP32',
        all_captured_coordinates_FP64=True,tail_values_are_prefix_representatives=True,frozen_weights_exported=False,MFU_qualified=False,training_quality_qualified=False)
    def publish():
        report.update(seconds=time.monotonic()-began,peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved(),peak_host_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
        with (output/'result.json').open('w') as file:file.write(json.dumps(parent.json_safe(report),indent=2,allow_nan=False)+'\n')
    try:
        publish()
        for capture in cases:
            spec=capture['descriptor'];stamp=Path(spec['path']).stat()
            assert [stamp.st_dev,stamp.st_ino,stamp.st_size,stamp.st_mtime_ns]==spec['checkpoint_stat'] and base.sha(capture['path'])==capture['sha256']
            values=load_file(capture['path']);assert set(values)=={'incoming'}
            incoming=values['incoming'].cuda();assert incoming.dtype==torch.bfloat16 and list(incoming.shape)==capture['shape'] and list(incoming.stride())==capture['source_stride']
            with safe_open(spec['path'],framework='pt',device='cpu') as reader:
                packed=reader.get_tensor(spec['stem']+'.weight_packed').cuda();scales=reader.get_tensor(spec['stem']+'.weight_scale').cuda()
            weight=decode.decode_weight(packed,scales);assert list(weight.shape)==spec['shape'] and weight.dtype==torch.bfloat16 and tuple(weight.stride())==(weight.shape[1],1)
            reference=incoming.double()@weight.double();zero=torch.zeros_like(incoming)
            native=lambda value:value@weight;name=control_name(capture)
            control=native if name=='torch' else lambda value:launches.matmul(torch,value,weight,config='original64_s3')
            row=dict(capture=capture,geometry=geometry(capture),control_name=name,
                native_Torch=measure(torch,native,incoming,reference,zero,timing=False),
                control=measure(torch,control,incoming,reference,zero,timing=True),candidates=[])
            for config in launches.CONFIGS:
                if config==name:item=dict(row['control'])
                else:
                    operation=lambda value:launches.matmul(torch,value,weight,config=config)
                    item=measure(torch,operation,incoming,reference,zero,timing=True)
                row['candidates'].append(dict(config=config,**item))
            report['cases'].append(row);publish()
            del incoming,values,packed,scales,weight,reference,zero,native,control,row
            gc.collect();torch.cuda.empty_cache()
        report.update(complete=True,**summarize(report['cases'],plan))
        assert torch.cuda.max_memory_reserved()<=plan['GPU_cap_bytes'] and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<=8*2**30
    except BaseException as error:
        report['error']=dict(type=type(error).__name__,message=str(error));raise
    finally:signal.alarm(0);publish()


def closed(directory):
    directory=Path(directory);job,launch,receipt=[base.read(directory/name) for name in ('job.json','launch.json','receipt.json')]
    assert receipt['exit_code']==0 and receipt['reason']=='completed' and not receipt['timed_out']
    assert job['gpus']==launch['gpus']==receipt['gpus']==list(range(6))
    pins=job['source_sha256'];assert launch['job_sha256']==base.sha(directory/'job.json') and launch['source_sha256']==pins
    for name,digest in pins.items():assert base.sha(directory/'sources'/digest)==digest,name
    path=job['command'][job['command'].index('--plan')+1];plan=base.read(directory/'sources'/pins[path]);report=base.read(directory/'worker/result.json')
    assert plan['configs']=={key:list(value) for key,value in launches.CONFIGS.items()}
    for module in (launches,launches.parent,launches.parent.parent):assert pins[str(Path(module.__file__).absolute())]==base.sha(module.__file__)
    assert report['complete'] and report['source_sha256']==plan['source_sha256'] and report['physical_gpu']==4
    originals=[]
    for record in plan['case_reports']:
        reference=record['report'];assert pins[reference['path']]==reference['sha256']
        originals.extend(base.read(directory/'sources'/reference['sha256'])[record['field']]['cases'])
    assert [row['capture'] for row in report['cases']]==originals and report['policy']==plan['policy']==POLICY
    assert report['updates']==report['actual_SFT_FLOPs_credited']==0 and not report['frozen_weights_exported']
    assert report['input_and_weight_dtype']=='BF16' and report['accumulation_dtype']=='FP32' and report['all_captured_coordinates_FP64']
    assert report['tail_values_are_prefix_representatives'] and 0<report['peak_GPU_reserved_bytes']<=8*2**30 and 0<report['peak_host_RSS_bytes']<=8*2**30
    summary=summarize(report['cases'],plan);assert all(report[key]==value for key,value in summary.items())
    return dict(schema='large_sft_fresh_composed_VJP_readout_v1',complete=True,**summary,policy=POLICY,
        job=dict(path=str(directory/'job.json'),sha256=base.sha(directory/'job.json')),
        result=dict(path=str(directory/'worker/result.json'),sha256=base.sha(directory/'worker/result.json')),
        MFU_qualified=False,training_quality_qualified=False,scope=__doc__)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--mode',choices=('run','readout'),default='run')
    parser.add_argument('--plan',type=Path);parser.add_argument('--closed',type=Path);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    if args.mode=='run':run(base.read(args.plan),args.output)
    else:
        with args.output.open('x') as file:file.write(json.dumps(closed(args.closed),indent=2,allow_nan=False)+'\n')
