"""Bounded six-rank packet/lifetime proof for receive-ahead activation wires.

Execute the retained natural-tail program twice with all16-bit BF16 payloads.
Delayed readers and asynchronous requests exercise both input-slot reuse and
pending output sends. Preserve failure packets; no model/MFU admission.
"""
import argparse
from datetime import timedelta
import inspect
import json
import os
from pathlib import Path
import resource
import signal
import time

try:
    from . import large_sft_overlap_wire_runtime as transport
    from . import large_sft_overlap_wire_schedule as schedule
    from . import large_sft_run as base
except ImportError:
    import large_sft_overlap_wire_runtime as transport
    import large_sft_overlap_wire_schedule as schedule
    import large_sft_run as base


def validate_plan(plan):
    assert plan['mode']=='overlap_wire_packets' and plan['updates']==0 and plan['passes']==2
    assert plan['worker_seconds']==120 and plan['GPU_cap_bytes']==6*2**30 and plan['rank_host_cap_bytes']==2*2**30
    reference=plan['wire_programs'];assert base.sha(reference['path'])==reference['sha256']
    retained=base.read(reference['path']);record=retained['records'][plan['wire_record']]
    assert record['repetition']==1 and record['variant']=='last_stage_natural_cap'
    compiled=record['compiled'];assert schedule.drain(compiled)['complete']
    for path,digest in plan['source_sha256'].items():assert base.sha(path)==digest,path
    return compiled


def offset(message,cycle):return (137*message+491*cycle)%16384-8192


def run(plan,output):
    from gpu_queue import UUIDS
    rank=int(os.environ['LOCAL_RANK']);assert int(os.environ['WORLD_SIZE'])==6 and rank in range(6)
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',')==[UUIDS[i] for i in range(6)]
    os.environ['TORCH_NCCL_BLOCKING_WAIT']='0'
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('120second receive-ahead wire proof')))
    signal.alarm(plan['worker_seconds']);began=time.monotonic()
    output.mkdir(parents=True,exist_ok=True);output=output/f'rank{rank}';output.mkdir(exist_ok=False)
    report=dict(schema='large_sft_overlap_wire_packet_rank_v1',rank=rank,passed=False,checks=[],scope=__doc__,source_sha256=plan['source_sha256'])
    def publish():
        report['peak_host_RSS_bytes']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
        assert report['peak_host_RSS_bytes']<=plan['rank_host_cap_bytes']
        (output/'result.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    try:
        compiled=validate_plan(plan)
        import torch
        import torch.distributed as dist
        from safetensors.torch import save_file
        assert torch.version.git_version==plan['expected_torch_commit']
        assert base.sha(inspect.getfile(dist.isend))==plan['expected_c10d_python_sha256']
        torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.cuda.set_device(rank)
        props=torch.cuda.get_device_properties(rank)
        assert str(props.uuid).lower().removeprefix('gpu-')==UUIDS[rank].lower().removeprefix('gpu-')
        torch.cuda.set_per_process_memory_fraction(plan['GPU_cap_bytes']/props.total_memory,rank)
        dist.init_process_group('nccl',timeout=timedelta(seconds=90))
        warm=torch.zeros((),device=rank);dist.all_reduce(warm);torch.cuda.synchronize(rank)
        stage=compiled['gpus'].index(rank);runtime=transport.Runtime(torch,dist,compiled,stage)
        pattern=torch.arange(1024*5376,dtype=torch.int32,device=rank).to(torch.int16).reshape(1,1024,5376)
        path=output/'base_pattern.safetensors';save_file(dict(base=pattern.cpu().contiguous()),str(path))
        report.update(runtime_uuid=str(props.uuid),device_index=rank,stage=stage,NCCL_version=torch.cuda.nccl.version(),
            TORCH_NCCL_BLOCKING_WAIT=os.environ['TORCH_NCCL_BLOCKING_WAIT'],base_pattern=dict(path=str(path),sha256=base.sha(path)),
            pattern_recipe='int16(base[:, :length] + ((137*message+491*pass)%16384-8192))',attempts=[])
        output_messages={tuple(wire['producer']):index for index,wire in enumerate(compiled['messages']) if wire['source']==stage}
        metadata=[(cycle,row['input_message'],row['document'],row['start'],row['end']) for cycle in range(2)
            for row in compiled['programs'][stage] if row['kind']=='compute' and row['input_slot'] is not None]
        device_metadata=torch.tensor(metadata,dtype=torch.int64,device=rank)
        failure_actual=torch.zeros_like(pattern);failure_expected=torch.zeros_like(pattern)
        failure_meta=torch.full((5,),-1,dtype=torch.int64,device=rank);captured=torch.zeros((),dtype=torch.bool,device=rank)
        counts=[]
        for cycle in range(2):
            def compute(row,incoming):
                nonlocal failure_meta,captured
                length=row['end']-row['start']
                if incoming is not None:
                    # Keep this read pending while later receives are posted.
                    torch.cuda._sleep(20000000)
                    expected=pattern[:,:length]+offset(row['input_message'],cycle)
                    actual=incoming.view(torch.int16)
                    count=torch.count_nonzero(actual!=expected);take=(count>0)&~captured
                    failure_actual[:,:length].copy_(torch.where(take,actual,failure_actual[:,:length]))
                    failure_expected[:,:length].copy_(torch.where(take,expected,failure_expected[:,:length]))
                    failure_meta=torch.where(take,device_metadata[len(counts)],failure_meta)
                    captured=captured|take;counts.append(count)
                if row['output_slot'] is None:return None
                message=output_messages[tuple(row['task'])]
                return (pattern[:,:length]+offset(message,cycle)).view(torch.bfloat16)
            report['attempts'].append(runtime.execute(compute))
        torch.cuda.synchronize(rank)
        mismatches=torch.stack(counts).cpu().tolist()
        report['checks']=[dict(cycle=meta[0],message=meta[1],document=meta[2],start=meta[3],end=meta[4],different_coordinates=int(count))
            for meta,count in zip(metadata,mismatches)]
        if any(mismatches):
            meta=failure_meta.cpu().tolist();length=meta[4]-meta[3];path=output/'first_difference.safetensors'
            save_file(dict(actual=failure_actual[:,:length].cpu().contiguous(),expected=failure_expected[:,:length].cpu().contiguous()),str(path))
            report['first_difference']=dict(metadata=meta,path=str(path),sha256=base.sha(path))
        report.update(peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated(rank),peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved(rank))
        publish();assert len(mismatches)==len(metadata) and not any(mismatches)
        assert report['peak_GPU_reserved_bytes']<=plan['GPU_cap_bytes']
        final=report['attempts'][-1]
        assert final['passes']==2 and final['computes']==768 and final['receives']==len(mismatches)
        assert final['pending_send_reuses']>0 and final['all_logical_owners_closed'] and final['all_requests_joined_to_current_stream']
        dist.barrier();torch.cuda.synchronize(rank);dist.destroy_process_group()
        report.update(passed=True,all_packet_bits_exact=True,all_requests_completed=True,
            model_activations_admitted=False,full_model_memory_admitted=False,MFU_qualified=False)
    except BaseException as error:
        report['error']=dict(type=type(error).__name__,message=str(error));raise
    finally:
        signal.alarm(0);report['wall_seconds']=time.monotonic()-began;publish()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(json.loads(args.plan.read_text()),args.output)
