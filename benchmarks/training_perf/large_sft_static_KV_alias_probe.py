"""Actual CUDA alias reuse for the retained three-document rolling schedule.

All mappings remain installed across two passes. Compare every backward causal
prefix against independent storage without host synchronization between reads
and reuse. Preserve the first full differing prefix on device until export.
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
    from . import large_sft_static_KV_alias as alias
except ImportError:
    import large_sft_static_KV_alias as alias

sha=alias.base.sha


def validate_plan(plan):
    assert plan['mode']=='static_KV_alias' and plan['updates']==0 and plan['physical_gpu'] in (2,5)
    assert plan['worker_seconds']==180 and plan['GPU_cap_bytes']==plan['host_cap_bytes']==12*2**30
    assert plan['physical_bytes']==alias.PHYSICAL and plan['passes']==2
    alias.validate_mapping(plan['page_mapping'])
    for path,digest in plan['source_sha256'].items():assert sha(path)==digest,path
    return plan


def run(plan,output):
    from gpu_queue import UUIDS
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',')==[UUIDS[i] for i in range(6)]
    os.environ['CUDA_VISIBLE_DEVICES']=UUIDS[plan['physical_gpu']]
    output.mkdir(parents=True,exist_ok=False);began=time.monotonic();pool=None
    report=dict(schema='large_sft_static_KV_alias_probe_v1',passed=False,physical_gpu=plan['physical_gpu'],
        source_sha256=plan['source_sha256'],scope=__doc__,checks=[],phase='setup')
    def publish():
        report['peak_host_RSS_bytes']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
        assert report['peak_host_RSS_bytes']<=plan['host_cap_bytes']
        if pool is not None:report['driver_calls']=pool.calls
        (output/'result.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('180second static KV alias proof')))
    signal.alarm(plan['worker_seconds'])
    try:
        import torch
        from cuda.bindings import driver
        from safetensors.torch import save_file
        assert torch.version.git_version==plan['expected_torch_commit']
        assert importlib.metadata.version('cuda-bindings')==plan['expected_cuda_bindings_version']
        torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.cuda.set_device(0)
        props=torch.cuda.get_device_properties(0)
        assert str(props.uuid).lower().removeprefix('gpu-')==UUIDS[plan['physical_gpu']].lower().removeprefix('gpu-')
        torch.cuda.set_per_process_memory_fraction((plan['GPU_cap_bytes']-alias.PHYSICAL)/props.total_memory)
        pool=alias.Pages(driver,plan['page_mapping']);views=[pool.tensor(torch,d) for d in range(3)]
        references=[torch.empty((8,32768,512),dtype=torch.int16,device='cuda') for _ in range(3)]
        pattern=torch.arange(8*1024*512,dtype=torch.int32,device='cuda').to(torch.int16).reshape(8,1024,512)
        path=output/'base_pattern.safetensors';save_file(dict(base=pattern.cpu().contiguous()),str(path))
        report.update(runtime_uuid=str(props.uuid),minimum_granularity=pool.minimum,
            external_physical_bytes=alias.PHYSICAL,reserved_virtual_bytes=alias.ARENA,
            base_pattern=dict(path=str(path),sha256=sha(path)),
            pattern_recipe='int16(base_pattern[:, :end-start] + 137*document + 53*(start//1024) + 491*pass)',
            page_mapping=plan['page_mapping'],schedule=plan['schedule'])
        # Independent initialized failure storage; never initialize the full
        # aliased document ranges, which could overwrite another live owner.
        failure_actual=torch.zeros((8,32768,512),dtype=torch.int16,device='cuda')
        failure_expected=torch.zeros_like(failure_actual);captured=torch.zeros((),dtype=torch.bool,device='cuda')
        failure_meta=torch.full((5,),-1,dtype=torch.int64,device='cuda')
        metadata=[(cycle,doc,start,end,step) for cycle in range(2)
            for step,(phase,doc,start,end) in enumerate(plan['schedule']) if phase=='backward']
        device_metadata=torch.tensor(metadata,dtype=torch.int64,device='cuda')
        producer,reader=(torch.cuda.Stream() for _ in range(2))
        producer.wait_stream(torch.cuda.current_stream());reader.wait_stream(torch.cuda.current_stream())
        failure_meta.record_stream(reader);captured.record_stream(reader)
        ledger=alias.Replay(plan['page_mapping']);ready={};counts=[];stale_checks=0
        setup_calls=len(pool.calls);pool.phase='rolling';report['phase']='rolling';publish()
        for cycle in range(2):
            ledger.begin()
            for step,(phase,doc,start,end) in enumerate(plan['schedule']):
                if phase=='forward':
                    with torch.cuda.stream(producer):
                        ledger.write(doc,start,end,producer)
                        values=pattern[:,:end-start]+137*doc+53*(start//1024)+491*cycle
                        views[doc][:,start:end].view(torch.bfloat16).copy_(values.view(torch.bfloat16))
                        references[doc][:,start:end].copy_(values)
                        event=torch.cuda.Event();event.record(producer);ready[doc]=event
                    del values
                elif phase=='begin_backward':
                    ledger.begin_backward(doc);reader.wait_event(ready[doc])
                elif phase=='backward':
                    ledger.read(doc,start,end)
                    with torch.cuda.stream(reader):
                        torch.cuda._sleep(200000000)
                        actual=views[doc][:,:end].clone();expected=references[doc][:,:end].contiguous()
                        count=torch.count_nonzero(actual!=expected);take=(count>0)&~captured
                        failure_actual[:,:end].copy_(torch.where(take,actual,failure_actual[:,:end]))
                        failure_expected[:,:end].copy_(torch.where(take,expected,failure_expected[:,:end]))
                        failure_meta=torch.where(take,device_metadata[len(counts)],failure_meta)
                        captured=captured|take;counts.append(count)
                        done=torch.cuda.Event();done.record(reader)
                    del actual,expected,count,take
                    retiring=[(cycle,doc,page) for page in range((start+2047)//2048,(end+2047)//2048)]
                    ledger.retire(doc,start,end,done)
                    for owner in retiring:
                        try:ledger.owned(owner)
                        except AssertionError:stale_checks+=1
                        else:raise AssertionError('Retired alias owner accepted')
                elif phase=='finish':ledger.finish(doc)
                elif phase=='recycle':assert doc==2 and ledger.mode[0]=='closed'
                else:raise AssertionError(phase)
                assert len(pool.calls)==setup_calls,'Mapping API called during rolling execution'
            assert not ledger.live and ledger.prefix==[0]*3
        reader.synchronize();producer.synchronize()
        mismatches=torch.stack(counts).cpu().tolist()
        report['checks']=[dict(cycle=meta[0],document=meta[1],start=meta[2],end=meta[3],schedule_step=meta[4],
            different_coordinates=int(n)) for meta,n in zip(metadata,mismatches)]
        if any(mismatches):
            meta=failure_meta.cpu().tolist();end=meta[3];path=output/'first_difference.safetensors'
            save_file(dict(actual=failure_actual[:,:end].cpu().contiguous(),expected=failure_expected[:,:end].cpu().contiguous()),str(path))
            report['first_difference']=dict(cycle=meta[0],document=meta[1],start=meta[2],end=end,schedule_step=meta[4],path=str(path),sha256=sha(path))
        report.update(physical_page_acquires=ledger.acquires,physical_page_releases=ledger.releases,
            stream_ordered_reuses=ledger.reuses,pending_read_reuses=ledger.pending_reuses,
            peak_live_page_bundles=ledger.peak,stale_owner_checks=stale_checks,rolling_mapping_API_calls=len(pool.calls)-setup_calls)
        publish();assert len(mismatches)==192 and not any(mismatches)
        assert ledger.acquires==ledger.releases==stale_checks==96 and ledger.reuses==75 and ledger.pending_reuses>0 and ledger.peak==21
        events=list(ledger.retired.values());assert len(events)==21
        try:pool.close(events)
        except AssertionError as error:assert str(error)=='Exported storage views remain live'
        else:raise AssertionError('Live aliased storage unmapped')
        del views
        report['peak_Torch_reserved_plus_external_bytes']=torch.cuda.max_memory_reserved()+alias.PHYSICAL
        assert report['peak_Torch_reserved_plus_external_bytes']<=plan['GPU_cap_bytes']
        pool.close(events)
        report.update(passed=True,all192_causal_prefix_reads_exact=True,live_storage_cleanup_rejected=True,
            external_physical_bytes_after_cleanup=pool.physical_bytes,all_mappings_handles_and_reservations_released=True,
            attention_admitted=False,full_model_memory_admitted=False,MFU_qualified=False)
    except BaseException as error:
        report['error']=dict(type=type(error).__name__,message=str(error));raise
    finally:
        signal.alarm(0);report['wall_seconds']=time.monotonic()-began;publish()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(validate_plan(json.loads(args.plan.read_text())),args.output)
