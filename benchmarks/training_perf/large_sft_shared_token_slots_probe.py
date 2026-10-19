"""Bounded pinned-slot/DMA proof; no training, arithmetic or MFU claim."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import time

try:
    from . import large_sft_shared_token_slots as ownership
    from . import large_sft_token_values as values
except ImportError:
    import large_sft_shared_token_slots as ownership
    import large_sft_token_values as values


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def validate_plan(plan):
    assert plan['mode']=='copy_only' and plan['updates']==0 and plan['physical_gpu'] in (2,5)
    assert plan['physical_slots']==2 and plan['documents']==6 and plan['worker_seconds']==240
    assert plan['GPU_cap_bytes']==plan['host_cap_bytes']==12*2**30
    assert plan['host_width']==sum(width for _,width in values.FIELDS)==59136
    assert plan['tokens_per_slot']==1024 and plan['tail_tokens']==468 and plan['root_width']==5376
    for path,digest in plan['source_sha256'].items():assert sha(path)==digest,path
    return plan


def run(plan,output):
    from gpu_queue import UUIDS
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',')==[UUIDS[i] for i in range(6)]
    os.environ['CUDA_VISIBLE_DEVICES']=UUIDS[plan['physical_gpu']]
    output.mkdir(parents=True,exist_ok=False)
    report=dict(schema='large_sft_shared_token_slots_DMA_v1',passed=False,physical_gpu=plan['physical_gpu'],
        source_sha256=plan['source_sha256'],checks=[],retirements=[],stale_owner_rejections=0,
        scope='Two pinned physical slots, six synthetic document owners, full1024/tail468 records with actual59136-field width and5376-root lookahead copies; all16bit patterns. No actualdecoder/globalKV/modelmemory/performance/quality admission.')
    began=time.monotonic()
    def publish():
        report['peak_host_RSS_bytes']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
        assert report['peak_host_RSS_bytes']<=plan['host_cap_bytes']
        (output/'result.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('240second pinned slot copy proof')))
    signal.alarm(plan['worker_seconds'])
    try:
        import torch
        from safetensors.torch import save_file
        torch.set_num_threads(2);torch.set_num_interop_threads(1)
        torch.cuda.set_per_process_memory_fraction(plan['GPU_cap_bytes']/torch.cuda.get_device_properties(0).total_memory)
        device=torch.device('cuda',0)
        producer,copy,consumer=(torch.cuda.Stream(device=device) for _ in range(3))
        elements=plan['tokens_per_slot']*plan['host_width']
        raw=torch.empty(2*elements,dtype=torch.bfloat16,pin_memory=True)
        views=ownership.independent_views(torch,raw.untyped_storage(),elements,2);del raw
        assert all(view.is_pinned() for view in views)
        assert views[1].data_ptr()-views[0].data_ptr()==elements*2
        assert views[0].untyped_storage().data_ptr()==views[1].untyped_storage().data_ptr()
        slots=ownership.Slots(views,copy);pending=[]
        report['pinned_storage']=dict(elements_per_slot=elements,slots=2,bytes=elements*4,
            same_storage=True,disjoint_pointer_offsets=True,all_independent_views_pinned=True)
        def write(document,start,tokens):
            lease=slots.acquire(document,start,tokens);count=tokens*plan['host_width']
            with torch.cuda.stream(producer):
                # Keep a real read pending at retirement; this is not a timing
                # benchmark. The single copy stream must order the reuse.
                torch.cuda._sleep(20000000)
                bits=((torch.arange(count,device=device,dtype=torch.int32)+document*137+start)%65536).to(torch.int16)
                payload=bits.view(torch.bfloat16);del bits
                ready=torch.cuda.Event();ready.record(producer)
            with torch.cuda.stream(copy):
                copy.wait_event(ready)
                slots.values[lease.slot][:count].copy_(payload,non_blocking=True)
                slots.written(lease,copy)
            payload.record_stream(copy)
            return dict(lease=lease,payload=payload,count=count)
        def read_and_retire(row):
            lease=row['lease'];root_elements=lease.tokens*plan['root_width']
            with torch.cuda.stream(copy):
                restored_root=slots.read(lease)[:root_elements].to(device,non_blocking=True)
                slots.read_enqueued(lease,copy)
                restored=slots.read(lease)[:row['count']].to(device,non_blocking=True)
                slots.read_enqueued(lease,copy)
                ready=torch.cuda.Event();ready.record(copy)
            assert slots.owned(lease)['reads']==2
            with torch.cuda.stream(consumer):
                consumer.wait_event(ready)
                saved,saved_root=restored.clone(),restored_root.clone()
                done=torch.cuda.Event();done.record(consumer)
            restored.record_stream(consumer);restored_root.record_stream(consumer)
            report['retirements'].append(dict(slot=lease.slot,generation=lease.generation,
                document=lease.document,start=lease.start,tokens=lease.tokens,
                both_old_reads_enqueued=True,old_H2D_ready_at_retirement=ready.query()))
            slots.retire(lease)
            pending.append({**row,'saved':saved,'saved_root':saved_root,'done':done})
            return lease
        active=[write(0,0,1024),write(0,31744,468)]
        for document in range(1,6):
            for index,(start,tokens) in enumerate(((0,1024),(31744,468))):
                other=active[1-index]['lease'];version=slots.read(other)._version
                old=read_and_retire(active[index]);active[index]=write(document,start,tokens)
                assert active[index]['lease'].slot==old.slot
                assert slots.read(other)._version==version,'Other document slot version was changed'
                try:slots.read(old)
                except AssertionError as error:
                    assert 'Stale' in str(error);report['stale_owner_rejections']+=1
                else:raise AssertionError('Old lease accepted after physical reuse')
        for row in active:read_and_retire(row)
        report['ownership']=slots.finish()
        assert len(pending)==len(report['retirements'])==12 and report['stale_owner_rejections']==10
        assert any(not row['old_H2D_ready_at_retirement'] for row in report['retirements'][:-2])
        current=torch.cuda.current_stream(device)
        for row in pending:
            current.wait_event(row['done']);lease=row['lease']
            for name,actual,expected in [('full_record',row['saved'],row['payload']),
                ('lookahead_root',row['saved_root'],row['payload'][:lease.tokens*plan['root_width']])]:
                equal=bool(torch.equal(actual.view(torch.int16),expected.view(torch.int16)))
                if not equal:
                    path=output/f'first_difference_doc{lease.document}_{lease.start}_{name}.safetensors'
                    save_file(dict(actual=actual.cpu().contiguous(),expected=expected.cpu().contiguous()),str(path))
                    report['first_difference']=dict(path=str(path),sha256=sha(path))
                report['checks'].append(dict(document=lease.document,start=lease.start,tokens=lease.tokens,
                    slot=lease.slot,generation=lease.generation,name=name,elements=actual.numel(),all16bit_patterns_equal=equal))
                publish();assert equal,'DMA replay differs after physical slot reuse'
        for stream in (producer,copy,consumer):stream.synchronize()
        assert all(row['done'].query() for row in pending)
        report.update(passed=True,all24_record_and_lookahead_copies_exact=True,
            old_read_was_pending_during_real_slot_reuse=True,all_three_streams_joined=True,
            peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved())
        assert report['peak_GPU_reserved_bytes']<=plan['GPU_cap_bytes']
    except BaseException as error:
        report['error']=dict(type=type(error).__name__,message=str(error));raise
    finally:
        signal.alarm(0);report['wall_seconds']=time.monotonic()-began;publish()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(validate_plan(json.loads(args.plan.read_text())),args.output)
