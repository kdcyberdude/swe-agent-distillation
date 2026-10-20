"""Actual GPU2 MLP-only raw versus lossless host-transfer component screen.

One current CUDA stream orders D2H before host reuse/H2D. Root/O operations and
training overlap are outside this component; no model lifetime or MFU claim.
Down is read before gate/up, matching the existing root lookahead dependency.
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
    from . import large_sft_lossless_boundary as codec
    from . import large_sft_run as base
except ImportError:
    import large_sft_lossless_boundary as codec
    import large_sft_run as base

LAYERS=(0,1,2,3,5)
TAILS=(334,357,396,398,413,468)
FIELDS=(('gate',21504),('up',21504),('down',5376))


def storage_mode(raw_bytes,encoded_bytes):
    assert type(raw_bytes) is type(encoded_bytes) is int and raw_bytes>0 and encoded_bytes>0
    return 'encoded' if encoded_bytes<raw_bytes else 'raw'


def validate_cases(rows):
    assert [row['layer'] for row in rows]==list(LAYERS)
    for row in rows:
        assert row['document']==row['start']==0 and row['end']==1024 and row['reset_warmup_only'] and row['original_raw_host_cache']
        assert row['actual_compute']['phase']=='F' and row['actual_compute']['repetition']==0
        assert not row['frozen_weights_exported']
        assert row['fields']=={name:dict(shape=[1,1024,width],dtype='torch.bfloat16') for name,width in FIELDS}
        assert Path(row['path']).is_relative_to(base.ROOT) and base.sha(row['path'])==row['sha256']
    return rows


def validate_plan(plan):
    assert plan['physical_gpu']==2 and plan['worker_seconds']==120 and plan['GPU_cap_bytes']==8*2**30
    assert plan['host_bound_GiB']==8 and plan['updates']==0 and plan['tail_prefix_rows']==list(TAILS)
    assert plan['minimum_speedup']==plan['maximum_single_case_cost_ratio']==plan['maximum_down_read_cost_ratio']==1.05
    for path,digest in plan['source_sha256'].items():assert base.sha(path)==digest,path
    for name in ('capture_readout','failed_sustained'):
        record=plan[name];assert base.sha(record['path'])==record['sha256']
    capture=base.read(plan['capture_readout']['path']);assert capture['passed'] and capture['all5_actual_GPU2_raw_host_MLP_records_retained']
    assert capture['capture_excluded_from_performance_promotion'] and capture['all_original_per_update_finite_Adam_SHA_change_replica_and_gradient_file_checks_retained']
    failure=base.read(plan['failed_sustained']['path']);assert not failure['MFU_qualified']
    assert plan['remaining_seconds_to50']==failure['partial_training']['additional_average_saving_needed_seconds']>0
    rows=validate_cases(capture['host_MLP_inputs'])
    for row in rows:assert plan['source_sha256'][row['path']]==row['sha256']
    return rows


def median(timing,key):
    samples=timing[key];assert len(samples)==5 and all(math.isfinite(value) and value>0 for value in samples)
    return statistics.median(samples)


def summarize(rows,plan,edges):
    assert [row['layer'] for row in rows]==list(LAYERS)
    assert all(row['tail_rows']==list(TAILS) and [item['rows'] for item in row['tails']]==list(TAILS) for row in rows)
    assert set(edges)=={'all65536_BF16_bit_patterns','zero'} and all(type(value) is bool for value in edges.values())
    exact=all(edges.values()) and all(row['words_exact'] and all(tail['words_exact'] for tail in row['tails']) for row in rows)
    native=sum(median(row['raw'],'total_seconds') for row in rows)
    packed=sum(median(row['packed'],'total_seconds') for row in rows)
    worst=max(median(row['packed'],'total_seconds')/median(row['raw'],'total_seconds') for row in rows)
    down=max(median(item['packed'],'down_read_seconds')/median(item['raw'],'down_read_seconds') for row in rows for item in [row,*row['tails']])
    gain=186*(native-packed)
    penalty=sum(min(0.,median(tail['raw'],'total_seconds')-median(tail['packed'],'total_seconds')) for row in rows for tail in row['tails'])
    adjusted=gain+penalty;speed=native/packed
    return dict(all_actual_full_tail_and_adversarial_words_exact=exact,full_component_speedup=speed,worst_full_case_cost_ratio=worst,
        worst_down_read_cost_ratio=down,conditional_full_packet_gain_seconds=gain,negative_tail_penalty_seconds=penalty,
        conditional_gain_after_tail_penalties=adjusted,positive_tail_timing_credit=0,
        passed=exact and speed>=plan['minimum_speedup'] and worst<=plan['maximum_single_case_cost_ratio']
            and down<=plan['maximum_down_read_cost_ratio'] and adjusted>plan['remaining_seconds_to50'],
        model_loop_gain_proven=False,model_lifetimes_qualified=False,conditional_gain_is_hardware_bound=False)


class Transfer:
    def __init__(self,torch,fields,rows):
        self.torch=torch;self.device=fields['down'].device
        self.fields=[fields[name][:,:rows].contiguous().reshape(-1) for name,_ in FIELDS]
        self.gate_up_values=self.fields[0].numel()+self.fields[1].numel()
        self.host=torch.empty(sum(value.numel() for value in self.fields)*2,dtype=torch.uint8,pin_memory=True)
        self.status=None

    def event(self):
        result=self.torch.cuda.Event(enable_timing=True);result.record();return result

    def raw(self):
        torch=self.torch;start=self.event();payload=torch.cat(self.fields)
        self.host.copy_(payload.view(torch.uint8),non_blocking=True);stored=self.event()
        boundary=self.gate_up_values*2
        down=self.host[boundary:].to(self.device,non_blocking=True).view(torch.bfloat16);down_ready=self.event()
        gateup=self.host[:boundary].to(self.device,non_blocking=True).view(torch.bfloat16);stop=self.event()
        return (start,stored,down_ready,stop),(gateup,down)

    def packed(self):
        torch=self.torch;start=self.event();groups=[torch.cat(self.fields[:2]),self.fields[2]];encoded=[];status=[]
        for value in groups:
            packed,metadata=codec.encode(torch,value)
            mode=storage_mode(value.numel()*2,packed.numel())
            chosen=packed if mode=='encoded' else value.view(torch.uint8)
            encoded.append((chosen,metadata,mode))
            status.append(dict(raw_bytes=value.numel()*2,encoded_bytes=packed.numel(),transferred_bytes=chosen.numel(),mode=mode))
        offset=0;spans=[]
        for chosen,metadata,mode in encoded:
            size=chosen.numel();self.host[offset:offset+size].copy_(chosen,non_blocking=True)
            spans.append((offset,size,metadata,mode));offset+=size
        assert offset<=self.host.numel();stored=self.event()
        def read(index):
            offset,size,metadata,mode=spans[index]
            value=self.host[offset:offset+size].to(self.device,non_blocking=True)
            return codec.decode(torch,value,metadata).reshape(-1) if mode=='encoded' else value.view(torch.bfloat16)
        down=read(1);down_ready=self.event();gateup=read(0);stop=self.event();self.status=status
        return (start,stored,down_ready,stop),(gateup,down)

    def exact(self,values):
        expected=(self.torch.cat(self.fields[:2]),self.fields[2])
        return all(self.torch.equal(a.view(self.torch.uint8),b.view(self.torch.uint8)) for a,b in zip(values,expected,strict=True))


def measure(torch,operation):
    functions={'raw':operation.raw,'packed':operation.packed}
    for function in functions.values():
        for _ in range(2):function()
    torch.cuda.synchronize();timings={key:dict(total_seconds=[],down_read_seconds=[]) for key in functions};exact=True
    for repetition in range(5):
        for key in (('raw','packed') if repetition%2==0 else ('packed','raw')):
            events=[]
            for _ in range(8):
                stamps,values=functions[key]();events.append(stamps)
            torch.cuda.synchronize();exact=exact and operation.exact(values)
            timings[key]['total_seconds'].append(sum(first.elapsed_time(last)/1000 for first,_,_,last in events)/8)
            timings[key]['down_read_seconds'].append(sum(stored.elapsed_time(down)/1000 for _,stored,down,_ in events)/8)
    return dict(**timings,words_exact=exact,storage=operation.status)


def run(plan,output):
    cases=validate_plan(plan)
    from gpu_queue import UUIDS
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',')==[UUIDS[index] for index in range(6)]
    os.environ['CUDA_VISIBLE_DEVICES']=UUIDS[2]
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('120second MLP codec screen')));signal.alarm(120)
    import torch
    from safetensors.torch import load_file
    assert not torch.cuda.is_initialized();torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.cuda.set_device(0)
    assert str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix('gpu-')==UUIDS[2].lower().removeprefix('gpu-')
    torch.cuda.set_per_process_memory_fraction(plan['GPU_cap_bytes']/torch.cuda.get_device_properties(0).total_memory)
    output=Path(output);output.mkdir(parents=True,exist_ok=False);started=time.monotonic()
    report=dict(schema='large_sft_host_MLP_codec_probe_v1',complete=False,passed=False,cases=[],edges={},physical_gpu=2,updates=0,
        source_sha256=plan['source_sha256'],actual_SFT_FLOPs_credited=0,frozen_weights_exported=False,
        one_current_stream_orders_all_DtoH_and_HtoD=True,tail_values_are_prefix_representatives=True,MFU_qualified=False,training_quality_qualified=False)
    def publish():
        report.update(seconds=time.monotonic()-started,peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved(),peak_host_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
        with (output/'result.json').open('w') as file:file.write(json.dumps(report,indent=2,allow_nan=False)+'\n')
    try:
        for name,value in [('all65536_BF16_bit_patterns',torch.arange(65536,device='cuda',dtype=torch.int32).to(torch.int16).view(torch.bfloat16)),
            ('zero',torch.zeros(1024,device='cuda',dtype=torch.bfloat16))]:
            encoded,metadata=codec.encode(torch,value);decoded=codec.decode(torch,encoded,metadata)
            report['edges'][name]=torch.equal(value.view(torch.uint8),decoded.view(torch.uint8))
        for capture in cases:
            fields=load_file(capture['path']);assert set(fields)=={name for name,_ in FIELDS}
            fields={name:value.cuda() for name,value in fields.items()}
            assert all(value.dtype==torch.bfloat16 and bool(torch.isfinite(value).all()) for value in fields.values())
            row=dict(layer=capture['layer'],capture=capture,tail_rows=list(TAILS),tails=[])
            for size in (1024,*TAILS):
                operation=Transfer(torch,fields,size);result=measure(torch,operation)
                if size==1024:row.update(result)
                else:row['tails'].append(dict(rows=size,**result))
                del operation;gc.collect()
            report['cases'].append(row);publish();del fields;torch.cuda.empty_cache()
        report.update(complete=True,**summarize(report['cases'],plan,report['edges']))
        assert torch.cuda.max_memory_reserved()<=plan['GPU_cap_bytes'] and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<=8*2**30
    except BaseException as error:report['error']=dict(type=type(error).__name__,message=str(error));raise
    finally:signal.alarm(0);publish()


def closed(directory):
    directory=Path(directory);job,launch,receipt=(base.read(directory/name) for name in ('job.json','launch.json','receipt.json'))
    assert receipt['exit_code']==0 and receipt['reason']=='completed' and not receipt['timed_out']
    assert job['gpus']==launch['gpus']==receipt['gpus']==list(range(6)) and launch['job_sha256']==base.sha(directory/'job.json')
    assert launch['source_sha256']==job['source_sha256']
    for path,digest in job['source_sha256'].items():assert base.sha(directory/'sources'/digest)==digest,path
    path=job['command'][job['command'].index('--plan')+1];plan=base.read(directory/'sources'/job['source_sha256'][path])
    report=base.read(directory/'worker/result.json');assert report['complete'] and report['source_sha256']==plan['source_sha256']
    original=base.read(directory/'sources'/plan['capture_readout']['sha256'])['host_MLP_inputs']
    assert [row['capture'] for row in report['cases']]==original and report['physical_gpu']==2 and report['updates']==0
    assert report['actual_SFT_FLOPs_credited']==0 and not report['frozen_weights_exported'] and report['one_current_stream_orders_all_DtoH_and_HtoD']
    assert 0<report['peak_GPU_reserved_bytes']<=8*2**30 and 0<report['peak_host_RSS_bytes']<=8*2**30
    assert set(report['edges'])=={'all65536_BF16_bit_patterns','zero'}
    summary=summarize(report['cases'],plan,report['edges']);assert all(report[key]==value for key,value in summary.items())
    return dict(schema='large_sft_host_MLP_codec_readout_v1',complete=True,**summary,edges=report['edges'],cases=report['cases'],
        job=dict(path=str(directory/'job.json'),sha256=base.sha(directory/'job.json')),result=dict(path=str(directory/'worker/result.json'),sha256=base.sha(directory/'worker/result.json')),
        root_O_work_and_training_overlap_outside_component=True,MFU_qualified=False,training_quality_qualified=False,scope=__doc__)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--mode',choices=('run','readout'),default='run');parser.add_argument('--plan',type=Path)
    parser.add_argument('--closed',type=Path);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    if args.mode=='run':run(base.read(args.plan),args.output)
    else:
        with args.output.open('x') as file:file.write(json.dumps(closed(args.closed),indent=2,allow_nan=False)+'\n')
