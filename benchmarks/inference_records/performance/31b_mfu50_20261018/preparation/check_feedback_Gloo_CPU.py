"""Two real CPU Gloo ranks; verify asynchronous feedback data and drain order."""
from datetime import timedelta
import json
import multiprocessing as mp
from pathlib import Path
import time

import torch
import torch.distributed as dist

from inference_31b_feedback_transport import finish_cpu


def rank(index,pipe):
    torch.set_num_threads(1)
    dist.init_process_group('gloo',init_method='file:///tmp/feedback_gloo_init',rank=index,world_size=2,timeout=timedelta(seconds=10))
    try:
        tensors=[torch.zeros((6,1),dtype=torch.int64),torch.zeros((2,6),dtype=torch.int32)]
        for tensor in tensors:dist.broadcast(tensor,src=1)
        if index==1:
            assert pipe.poll(10) and pipe.recv()=='arm';pipe.send('armed');start=time.monotonic()
            time.sleep(.1);released=time.monotonic()
            tensors[0].fill_(101);tensors[1][0].fill_(201);tensors[1][1].fill_(301)
            for tensor in tensors:dist.broadcast(tensor,src=1)
            pipe.send(dict(producer_delay_seconds=released-start))
        else:
            pipe.send('arm');assert pipe.poll(10) and pipe.recv()=='armed'
            works=[dist.broadcast(t,src=1,async_op=True) for t in tensors]
            pending=[not w.is_completed() for w in works];events=[]
            def copy():
                assert [t.tolist() for t in tensors]==[[[101]]*6,[[201]*6,[301]*6]]
                events.append('copy')
            finish_cpu(works,copy,lambda:events.append('drain'))
            assert events==['copy','drain'] and all(pending)
            assert pipe.poll(10);producer=pipe.recv();assert producer['producer_delay_seconds']>=.099
            Path('/tmp/feedback_CPU_result.json').write_text(json.dumps(dict(CPU_only=True,GPU_devices=0,
                native_Gloo_async_feedback_passed=True,both_works_pending_before_wait=pending,
                producer=producer,actual_payload_shapes=[list(t.shape) for t in tensors],
                actual_payload_dtypes=[str(t.dtype) for t in tensors],native_work_wait_and_copy_drain_order_passed=True)))
        assert not torch.cuda.is_initialized()
    finally:dist.destroy_process_group()


if __name__=='__main__':
    context=mp.get_context('spawn');a,b=context.Pipe();processes=[]
    try:
        for index,pipe in enumerate((a,b)):
            p=context.Process(target=rank,args=(index,pipe));p.start();processes.append(p)
        a.close();b.close();deadline=time.monotonic()+25
        for p in processes:p.join(timeout=max(0,deadline-time.monotonic()))
        assert all(not p.is_alive() and p.exitcode==0 for p in processes)
        print(Path('/tmp/feedback_CPU_result.json').read_text())
    finally:
        for p in processes:
            if p.is_alive():p.terminate()
        for p in processes:p.join(timeout=3)
