"""Six-rank memory proof for the fixed six-document K/V stage schedules.

Each rank uses its actual visible CUDA ordinal and stage-specific page map.
Two passes compare all384 backward prefixes against independent device storage
without synchronizing the host between reads and reuse. No model or NCCL math.
"""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import resource
import signal
import time

try:
    from . import large_sft_six_document_KV as memory
except ImportError:
    import large_sft_six_document_KV as memory

sha=memory.alias.base.sha


def read_reference(reference):
    assert sha(reference['path'])==reference['sha256']
    return json.loads(Path(reference['path']).read_text())


def validate_plan(plan):
    assert plan['mode']=='six_document_static_KV' and plan['updates']==0 and plan['passes']==2
    assert plan['worker_seconds']==180 and plan['GPU_cap_bytes']==12*2**30
    assert plan['rank_host_cap_bytes']==2*2**30 and plan['totals']==list(memory.TOTALS)
    decoder=read_reference(plan['decoder_admission'])
    assert decoder['admitted'] and decoder['both_architectures_global59_Y_gX_LoRA_alias_lifetimes_passed']
    planning=read_reference(plan['planning_receipt'])
    selected=planning['records'][plan['planning_record']]
    assert selected['repetition']==1 and selected['variant']=='last_stage_natural_cap'
    assert len(plan['cases'])==6
    for rank,case in enumerate(plan['cases']):
        assert case['physical_gpu']==rank
        source=next(row for row in selected['stages'] if row['physical_gpu']==rank)
        expected=[source['page_mapping'][str(doc)] for doc in range(6)]
        assert case['page_mapping']==expected and case['sequence']==source['operation_sequence']
        assert memory.slots(expected)==case['physical_bundles']==source['peak_live_KV_pages']
    for path,digest in plan['source_sha256'].items():assert sha(path)==digest,path
    return plan


def operations(sequence):
    begun=set()
    for phase,doc,start,end in sequence:
        assert phase in ('F','B')
        if phase=='B' and doc not in begun:
            begun.add(doc);yield 'begin_backward',doc,None,None
        yield ('forward' if phase=='F' else 'backward'),doc,start,end
        if phase=='B' and start==0:yield 'finish',doc,None,None
    assert begun==set(range(6))


def run(plan,output):
    from gpu_queue import UUIDS
    rank=int(os.environ['LOCAL_RANK']);assert int(os.environ['WORLD_SIZE'])==6 and rank in range(6)
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',')==[UUIDS[i] for i in range(6)]
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('180second six-document KV proof')))
    signal.alarm(plan['worker_seconds']);began=time.monotonic();pool=None
    output.mkdir(parents=True,exist_ok=True);output=output/f'rank{rank}';output.mkdir(exist_ok=False)
    report=dict(schema='large_sft_six_document_KV_rank_v1',rank=rank,passed=False,checks=[],scope=__doc__,source_sha256=plan['source_sha256'])
    def publish():
        report['peak_host_RSS_bytes']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
        assert report['peak_host_RSS_bytes']<=plan['rank_host_cap_bytes']
        if pool is not None:report['driver_calls']=pool.calls
        (output/'result.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    try:
        validate_plan(plan)
        import torch
        from cuda.bindings import driver
        from safetensors.torch import save_file
        assert torch.version.git_version==plan['expected_torch_commit']
        assert importlib.metadata.version('cuda-bindings')==plan['expected_cuda_bindings_version']
        torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.cuda.set_device(rank)
        props=torch.cuda.get_device_properties(rank)
        assert str(props.uuid).lower().removeprefix('gpu-')==UUIDS[rank].lower().removeprefix('gpu-')
        case=plan['cases'][rank];physical=case['physical_bundles']*8*memory.PAGE
        torch.cuda.set_per_process_memory_fraction((plan['GPU_cap_bytes']-physical)/props.total_memory,rank)
        pool=memory.Pages(driver,case['page_mapping'],rank);views=[pool.tensor(torch,doc) for doc in range(6)]
        references=[torch.empty((8,32768,512),dtype=torch.int16,device=rank) for _ in range(6)]
        pattern=torch.arange(8*1024*512,dtype=torch.int32,device=rank).to(torch.int16).reshape(8,1024,512)
        path=output/'base_pattern.safetensors';save_file(dict(base=pattern.cpu().contiguous()),str(path))
        report.update(runtime_uuid=str(props.uuid),device_index=rank,minimum_granularity=pool.minimum,
            external_physical_bytes=physical,reserved_virtual_bytes=memory.ARENA,page_mapping=case['page_mapping'],
            actual_schedule=list(operations(case['sequence'])),base_pattern=dict(path=str(path),sha256=sha(path)),
            pattern_recipe='int16(base[:, :end-start] +137*document +53*(start//1024) +491*pass)')
        failure_actual=torch.zeros((8,32768,512),dtype=torch.int16,device=rank)
        failure_expected=torch.zeros_like(failure_actual);captured=torch.zeros((),dtype=torch.bool,device=rank)
        failure_meta=torch.full((5,),-1,dtype=torch.int64,device=rank)
        schedule=list(operations(case['sequence']))
        metadata=[(cycle,doc,start,end,step) for cycle in range(2)
            for step,(phase,doc,start,end) in enumerate(schedule) if phase=='backward']
        device_metadata=torch.tensor(metadata,dtype=torch.int64,device=rank)
        producer,reader=(torch.cuda.Stream(device=rank) for _ in range(2))
        producer.wait_stream(torch.cuda.current_stream());reader.wait_stream(torch.cuda.current_stream())
        failure_meta.record_stream(reader);captured.record_stream(reader)
        ledger=memory.Replay(case['page_mapping']);ready={};counts=[];stale_checks=0
        setup_calls=len(pool.calls);pool.phase='rolling';publish()
        for cycle in range(2):
            ledger.begin()
            for phase,doc,start,end in schedule:
                if phase=='forward':
                    with torch.cuda.stream(producer):
                        ledger.write(doc,start,end,producer)
                        values=pattern[:,:end-start]+137*doc+53*(start//1024)+491*cycle
                        views[doc][:,start:end].view(torch.bfloat16).copy_(values.view(torch.bfloat16))
                        references[doc][:,start:end].copy_(values)
                        event=torch.cuda.Event();event.record(producer);ready[doc]=event
                    del values
                elif phase=='begin_backward':ledger.begin_backward(doc);reader.wait_event(ready[doc])
                elif phase=='backward':
                    ledger.read(doc,start,end)
                    with torch.cuda.stream(reader):
                        torch.cuda._sleep(50000000)
                        actual=views[doc][:,:end].clone();expected=references[doc][:,:end].contiguous()
                        count=torch.count_nonzero(actual!=expected);take=(count>0)&~captured
                        failure_actual[:,:end].copy_(torch.where(take,actual,failure_actual[:,:end]))
                        failure_expected[:,:end].copy_(torch.where(take,expected,failure_expected[:,:end]))
                        failure_meta=torch.where(take,device_metadata[len(counts)],failure_meta)
                        captured=captured|take;counts.append(count)
                        done=torch.cuda.Event();done.record(reader)
                    del actual,expected,count,take
                    retired=[(cycle,doc,page) for page in range((start+2047)//2048,(end+2047)//2048)]
                    ledger.retire(doc,start,end,done)
                    for owner in retired:
                        try:ledger.owned(owner)
                        except AssertionError:stale_checks+=1
                        else:raise AssertionError('Retired page owner accepted')
                else:assert phase=='finish';ledger.finish(doc)
                assert len(pool.calls)==setup_calls,'Mapping API in rolling execution'
            assert not ledger.live and ledger.prefix==[0]*6
        reader.synchronize();producer.synchronize()
        mismatches=torch.stack(counts).cpu().tolist()
        report['checks']=[dict(cycle=meta[0],document=meta[1],start=meta[2],end=meta[3],schedule_step=meta[4],
            different_coordinates=int(n)) for meta,n in zip(metadata,mismatches)]
        if any(mismatches):
            meta=failure_meta.cpu().tolist();end=meta[3];path=output/'first_difference.safetensors'
            save_file(dict(actual=failure_actual[:,:end].cpu().contiguous(),expected=failure_expected[:,:end].cpu().contiguous()),str(path))
            report['first_difference']=dict(metadata=meta,path=str(path),sha256=sha(path))
        report.update(physical_page_acquires=ledger.acquires,physical_page_releases=ledger.releases,stale_owner_checks=stale_checks,
            stream_ordered_reuses=ledger.reuses,pending_read_reuses=ledger.pending_reuses,peak_live_page_bundles=ledger.peak,
            rolling_mapping_API_calls=len(pool.calls)-setup_calls)
        publish();assert len(mismatches)==384 and not any(mismatches)
        assert ledger.acquires==ledger.releases==stale_checks==192 and ledger.reuses==192-case['physical_bundles']
        assert ledger.pending_reuses>0 and ledger.peak==case['physical_bundles']
        events=list(ledger.retired.values());assert len(events)==case['physical_bundles']
        try:pool.close(events)
        except AssertionError as error:assert str(error)=='Exported storage views remain live'
        else:raise AssertionError('Live exported storage unmapped')
        del views
        report['peak_Torch_reserved_plus_external_bytes']=torch.cuda.max_memory_reserved()+physical
        assert report['peak_Torch_reserved_plus_external_bytes']<=plan['GPU_cap_bytes']
        pool.close(events)
        report.update(passed=True,live_storage_cleanup_rejected=True,external_physical_bytes_after_cleanup=pool.physical_bytes,
            all_mappings_handles_and_reservations_released=True,full_model_memory_admitted=False,MFU_qualified=False)
    except BaseException as error:
        report['error']=dict(type=type(error).__name__,message=str(error));raise
    finally:
        signal.alarm(0);report['wall_seconds']=time.monotonic()-began;publish()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(json.loads(args.plan.read_text()),args.output)
