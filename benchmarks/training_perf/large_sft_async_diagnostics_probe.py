"""Synthetic CUDA ordering/byte witness for asynchronous SFT diagnostics.

No model loading, optimizer update, actual SFT FLOPs or performance admission.
Use all220 small BF16 parameters, delayed stream work, three mutations and
bounded slot reuse; compare every snapshot SHA and owned file to CPU gold.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import time

try:
    from . import large_sft_async_diagnostics as diagnostics
    from . import large_sft_run as base
except ImportError:
    import large_sft_async_diagnostics as diagnostics
    import large_sft_run as base


def original_digest(torch,parameters):
    result=hashlib.sha256()
    for parameter in parameters:result.update(parameter.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return result.hexdigest()


def gold(torch,rank):
    parameters=[(torch.arange(64,dtype=torch.bfloat16).reshape(32,2)+index%3+rank) for index in range(220)]
    send=torch.arange(48,dtype=torch.bfloat16).reshape(6,8)+rank
    initial=[value.clone() for value in parameters];initial_send=send.clone()
    rows=[]
    for repetition in range(3):
        if repetition==1:
            for value,original in zip(parameters,initial,strict=True):value.copy_(original)
            send.copy_(initial_send)
        before=original_digest(torch,parameters)
        for parameter in parameters:parameter.add_(4 if repetition==0 else 2)
        send.add_(4 if repetition==0 else 1)
        rows.append(dict(repetition=repetition,before_sha256=before,after_sha256=original_digest(torch,parameters),owned=send.clone()))
    return rows


def validate_plan(plan):
    assert plan['mode']=='async_diagnostic_copy_witness' and plan['updates']==0 and plan['worker_seconds']==60
    assert plan['GPU_cap_bytes']==2**30 and plan['rank_host_cap_bytes']==2*2**30
    assert plan['synthetic_mutations']==3 and plan['parameters']==220 and plan['sleep_cycles']==100000000
    for path,digest in plan['source_sha256'].items():assert base.sha(path)==digest,path
    return plan


def run(plan,output):
    validate_plan(plan)
    from gpu_queue import UUIDS
    rank=int(os.environ['LOCAL_RANK']);assert int(os.environ['WORLD_SIZE'])==6 and rank in range(6)
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',')==[UUIDS[i] for i in range(6)]
    output=Path(output)/f'rank{rank}';output.mkdir(parents=True,exist_ok=False);began=time.monotonic()
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('60second async diagnostic witness')));signal.alarm(60)
    report=dict(schema='large_sft_async_diagnostic_GPU_rank_v1',rank=rank,passed=False,source_sha256=plan['source_sha256'],
        native_SFT_work_executed=False,actual_SFT_FLOPs_credited=0,optimizer_updates=0,model_overhead_qualified=False,MFU_qualified=False)
    def publish():
        report.update(wall_seconds=time.monotonic()-began,peak_host_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
        with (output/'result.json').open('w') as file:file.write(json.dumps(report,indent=2,allow_nan=False)+'\n')
    try:
        import torch
        from safetensors.torch import load_file
        torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.cuda.set_device(rank)
        props=torch.cuda.get_device_properties(rank)
        assert torch.version.git_version==plan['expected_torch_commit']
        assert str(props.uuid).lower().removeprefix('gpu-')==UUIDS[rank].lower().removeprefix('gpu-')
        torch.cuda.set_per_process_memory_fraction(plan['GPU_cap_bytes']/props.total_memory,rank)
        report.update(runtime_uuid=str(props.uuid),torch_git_version=torch.version.git_version)
        parameters=[torch.nn.Parameter((torch.arange(64,dtype=torch.bfloat16).reshape(32,2)+index%3+rank).to(rank)) for index in range(220)]
        send=(torch.arange(48,dtype=torch.bfloat16).reshape(6,8)+rank).to(rank)
        initial=[value.detach().clone() for value in parameters];initial_send=send.clone()
        helper=diagnostics.Diagnostics(torch,rank,parameters,send)
        entries=[dict(owner=rank,name='synthetic_copy_witness',shape=[8],elements=8,offset=0)]
        for repetition in range(3):
            if repetition==1:
                with torch.no_grad():
                    for value,original in zip(parameters,initial,strict=True):value.copy_(original)
                    send.copy_(initial_send)
            torch.cuda._sleep(plan['sleep_cycles'])
            token=helper.before(parameters,repetition)
            with torch.no_grad():
                for parameter in parameters:parameter.add_(4 if repetition==0 else 2)
                send.add_(4 if repetition==0 else 1)
            helper.after(token,parameters)
            helper.submit(token,send,output/f'rank{rank}.rep{repetition}.owned_document_gradients.safetensors',entries)
        proof=helper.finish();expected=gold(torch,rank)
        assert len(proof['records'])==3 and proof['all_hash_change_checks_and_gradient_files_complete']
        for record,wanted in zip(proof['records'],expected,strict=True):
            actual=record['adapter_byte_evidence']
            assert actual['repetition']==wanted['repetition'] and actual['parameters']==220 and actual['actual_adapter_bytes_changed']
            assert actual['before_sha256']==wanted['before_sha256'] and actual['after_sha256']==wanted['after_sha256']
            path=record['owned_document_gradients']['path'];value=load_file(path)['owned_document_gradients']
            assert value.dtype==torch.bfloat16 and torch.equal(value.view(torch.uint8),wanted['owned'].view(torch.uint8))
            assert base.sha(path)==record['owned_document_gradients']['sha256']
        report.update(passed=True,diagnostics=proof,all220_ordered_before_after_SHA_and_owned_words_match_CPU_gold=True,
            synthetic_state_mutations=3,synthetic_warmup_reset=True,all_byte_hash_and_gradient_file_fields_retained=True,peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved(rank),
            peak_host_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
        assert report['peak_GPU_reserved_bytes']<=plan['GPU_cap_bytes'] and report['peak_host_RSS_bytes']<=plan['rank_host_cap_bytes']
    except BaseException as error:
        report['error']=dict(type=type(error).__name__,message=str(error));raise
    finally:
        signal.alarm(0);publish()


def closed(directory):
    import torch
    from safetensors.torch import load_file
    directory=Path(directory);job,launch,receipt=[base.read(directory/name) for name in ('job.json','launch.json','receipt.json')]
    assert receipt['exit_code']==0 and receipt['reason']=='completed' and not receipt['timed_out']
    assert job['gpus']==launch['gpus']==receipt['gpus']==list(range(6))
    pins=job['source_sha256'];assert launch['job_sha256']==base.sha(directory/'job.json') and launch['source_sha256']==pins
    for name,digest in pins.items():assert base.sha(directory/'sources'/digest)==digest,name
    command=job['command'];assert Path(command[0]).resolve()==(base.ROOT/'benchmarks/.venv/bin/torchrun').resolve() and '--nproc-per-node=6' in command
    path=command[command.index('--plan')+1];plan=base.read(directory/'sources'/pins[path])
    assert plan['mode']=='async_diagnostic_copy_witness' and plan['updates']==0 and plan['worker_seconds']==60
    assert plan['parameters']==220 and plan['synthetic_mutations']==3 and plan['sleep_cycles']==100000000
    assert pins[str(Path(diagnostics.__file__).absolute())]==base.sha(diagnostics.__file__)
    results=[]
    for rank in range(6):
        result=base.read(directory/'worker'/f'rank{rank}/result.json');proof=result['diagnostics']
        assert result['rank']==rank and result['passed'] and result['source_sha256']==plan['source_sha256']
        assert result['torch_git_version']==plan['expected_torch_commit']=='cf30153c4c131c8164ee7798e5022d810682e2cb'
        assert result['runtime_uuid'].lower().removeprefix('gpu-')==launch['uuids'][rank].lower().removeprefix('gpu-')
        assert result['all220_ordered_before_after_SHA_and_owned_words_match_CPU_gold'] and result['synthetic_state_mutations']==3
        assert result['synthetic_warmup_reset']
        assert not result['native_SFT_work_executed'] and result['actual_SFT_FLOPs_credited']==result['optimizer_updates']==0
        assert 0<result['peak_GPU_reserved_bytes']<=2**30 and 0<result['peak_host_RSS_bytes']<=2*2**30 and 0<result['wall_seconds']<=60
        assert proof['rank']==rank and proof['updates_including_reset_warmup']==len(proof['records'])==3 and proof['slots']==2
        assert proof['all_hash_change_checks_and_gradient_files_complete'] and proof['all_buffers_returned'] and proof['worker_thread_closed']
        assert proof['parameter_copies_ordered_on_original_stream'] and proof['host_reads_only_after_copy_event'] and not proof['actual_GPU_execution_verified']
        for record,wanted in zip(proof['records'],gold(torch,rank),strict=True):
            actual=record['adapter_byte_evidence'];assert actual['repetition']==wanted['repetition']
            assert actual['before_sha256']==wanted['before_sha256'] and actual['after_sha256']==wanted['after_sha256']
            assert record['host_access_after_successful_event_query'] and record['background_owning_device_verified']
            assert record['event_recorded_monotonic_seconds']<=record['event_query_succeeded_monotonic_seconds']<=record['hash_finished_monotonic_seconds']<=record['persistence_finished_monotonic_seconds']
            reference=record['owned_document_gradients'];assert base.sha(reference['path'])==reference['sha256']
            actual=load_file(reference['path'])['owned_document_gradients'];assert torch.equal(actual.view(torch.uint8),wanted['owned'].view(torch.uint8))
        results.append(dict(rank=rank,ordered_parameter_SHA_snapshots=6,owned_gradient_files=3,slots_returned=True,thread_closed=True))
    return dict(schema='large_sft_async_diagnostic_GPU_readout_v1',passed=True,all6_current_stream_snapshots_event_reads_SHA_and_files_verified=True,
        records=results,whole_queue_job_seconds=receipt['wall_seconds'],source_sha256=plan['source_sha256'],
        job=dict(path=str(directory/'job.json'),sha256=base.sha(directory/'job.json')),native_SFT_work_executed=False,
        model_overhead_qualified=False,MFU_qualified=False,scope=__doc__)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--mode',choices=('run','readout'),default='run')
    parser.add_argument('--plan',type=Path);parser.add_argument('--closed',type=Path);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    if args.mode=='run':run(base.read(args.plan),args.output)
    else:
        with args.output.open('x') as file:file.write(json.dumps(closed(args.closed),indent=2,allow_nan=False)+'\n')
