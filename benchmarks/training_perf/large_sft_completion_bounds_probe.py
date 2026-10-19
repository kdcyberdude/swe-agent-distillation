"""Actual-device event/host-copy witness and bounded observer overhead screen.

Synthetic work validates completion observation only. It earns no native SFT
FLOPs or sustained MFU credit and does not prove observer overhead in a model.
"""
import argparse
import json
import os
from pathlib import Path
import resource
import signal
import time
from threading import get_ident
from types import SimpleNamespace

try:
    from . import large_sft_completion_bounds as completion
    from . import large_sft_VMM_canary as base
except ImportError:
    import large_sft_completion_bounds as completion
    import large_sft_VMM_canary as base


class WitnessCUDA:
    def __init__(self,cuda,host,rank):
        self.cuda,self.host,self.rank=cuda,host,rank
        self.owner=get_ident();self.events=[];self.witnesses=[]

    def __getattr__(self,name):return getattr(self.cuda,name)

    def Event(self):
        original=self.cuda.Event();index=len(self.events);self.events.append(original)
        def query():
            ready=original.query()
            if ready:
                assert get_ident()!=self.owner and self.cuda.current_device()==self.rank
                assert int(self.host[index].item())==index+1,'End event preceded its queued DtoH witness'
                self.witnesses.append(dict(index=index,after_query_and_host_read=time.monotonic()))
            return ready
        return SimpleNamespace(record=original.record,query=query)


def sample(rank,index):
    return dict(rank=rank,repetition=1,layer=index%60,document=index%6,phase='forward',start=0,end=1024)


def validate_plan(plan):
    assert plan['mode']=='CUDA_completion_bounds' and plan['updates']==0
    assert plan['worker_seconds']==60 and plan['GPU_cap_bytes']==2**30 and plan['rank_host_cap_bytes']==2*2**30
    assert plan['functional_events']==128 and plan['timing_events']==4620 and plan['measured_passes_per_arm']==3
    assert plan['functional_sleep_cycles']==20000000 and plan['timing_sleep_cycles']==1000000
    for path,digest in plan['source_sha256'].items():assert base.sha(path)==digest,path
    return plan


def run(plan,output):
    from gpu_queue import UUIDS
    rank=int(os.environ['LOCAL_RANK']);assert int(os.environ['WORLD_SIZE'])==6 and rank in range(6)
    assert os.environ['CUDA_VISIBLE_DEVICES'].split(',')==[UUIDS[i] for i in range(6)]
    validate_plan(plan);output.mkdir(parents=True,exist_ok=True);output=output/f'rank{rank}';output.mkdir(exist_ok=False)
    began=time.monotonic()
    report=dict(schema='large_sft_completion_bounds_GPU_rank_v1',rank=rank,passed=False,source_sha256=plan['source_sha256'],
        timings=[],native_SFT_work_executed=False,MFU_qualified=False,model_overhead_qualified=False,scope=__doc__)
    def publish():
        report['peak_host_RSS_bytes']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
        assert report['peak_host_RSS_bytes']<=plan['rank_host_cap_bytes']
        (output/'result.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('60second completion proof')))
    signal.alarm(plan['worker_seconds'])
    try:
        import torch
        torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.cuda.set_device(rank)
        props=torch.cuda.get_device_properties(rank);device=torch.device('cuda',rank)
        assert torch.version.git_version==plan['expected_torch_commit']
        assert str(props.uuid).lower().removeprefix('gpu-')==UUIDS[rank].lower().removeprefix('gpu-')
        torch.cuda.set_per_process_memory_fraction(plan['GPU_cap_bytes']/props.total_memory,rank)
        report['runtime_uuid']=str(props.uuid)
        count=plan['functional_events'];host=torch.zeros(count,dtype=torch.int32,pin_memory=True)
        assert host.is_pinned();values=torch.zeros(count,dtype=torch.int32,device=device)
        cuda=WitnessCUDA(torch.cuda,host,rank);proxy=SimpleNamespace(cuda=cuda,device=torch.device)
        observer=completion.Observer(proxy,rank)
        for index in range(count):
            before=time.monotonic();torch.cuda._sleep(plan['functional_sleep_cycles'])
            values[index:index+1].fill_(index+1)
            host[index:index+1].copy_(values[index:index+1],non_blocking=True)
            observer.submit(sample(rank,index),before)
        torch.cuda.synchronize(rank);proof=observer.finish()
        assert not observer.thread.is_alive() and len(cuda.witnesses)==len(proof['samples'])==count
        assert torch.equal(host,torch.arange(1,count+1,dtype=torch.int32))
        for index,(witness,row) in enumerate(zip(cuda.witnesses,proof['samples'])):
            assert witness['index']==index and row['rank']==rank
            assert proof['coverage_monotonic_seconds'][0]<=row['enqueue_before_monotonic_seconds']<witness['after_query_and_host_read']<=row['completion_observed_monotonic_seconds']<=proof['coverage_monotonic_seconds'][1]
        report['functional_proof']=dict(observer=proof,witnesses=cuda.witnesses,pinned_host_copy_values_exact=True,
            all_queries_on_owning_device_and_background_thread=True,all_upper_bounds_after_successful_query_and_host_read=True)
        del observer,cuda,proxy,host,values,proof
        count=plan['timing_events'];values=torch.empty(count,dtype=torch.int32,device=device)
        def timed(arm,count,warm=False):
            observer=completion.Observer(torch,rank) if arm=='observed' else None
            torch.cuda.synchronize(rank);start=time.monotonic()
            for index in range(count):
                before=time.monotonic() if observer else None
                torch.cuda._sleep(plan['timing_sleep_cycles']);values[index:index+1].fill_(index+1)
                if observer:observer.submit(sample(rank,index),before)
            torch.cuda.synchronize(rank);elapsed=time.monotonic()-start
            if observer:
                proof=observer.finish()
                assert proof['observed_operations']==count and proof['all_events_observed_and_observer_thread_closed']
                assert all(row['completion_observed_monotonic_seconds']>row['enqueue_before_monotonic_seconds'] for row in proof['samples'])
            including_retirement=time.monotonic()-start
            assert torch.equal(values[:count].cpu(),torch.arange(1,count+1,dtype=torch.int32))
            if not warm:report['timings'].append(dict(arm=arm,operations=count,seconds=elapsed,includes_final_CUDA_wait=True,
                seconds_including_observer_retirement=including_retirement,
                observer_finish_outside_first_clock=True,actual_original_operation_bytes_exact=True))
            publish()
        for arm in ('control','observed'):timed(arm,128,True)
        order=['control','observed','observed','control','control','observed']
        for arm in (order if rank%2==0 else order[::-1]):timed(arm,count)
        report.update(passed=True,all_actual_completion_witnesses_passed=True,all_observer_threads_closed=True,
            peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved(rank))
        assert report['peak_GPU_reserved_bytes']<=plan['GPU_cap_bytes']
    except BaseException as error:
        report['error']=dict(type=type(error).__name__,message=str(error));raise
    finally:
        signal.alarm(0);report['wall_seconds']=time.monotonic()-began;publish()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(json.loads(args.plan.read_text()),args.output)
