"""Matched critical-stage service screen at eight versus 32 CUDA connections.

Retain the admitted full-stage proxy inputs, arithmetic, allocator meter and
two-pass cache lifetimes. Observe packet spans without synchronizing between
packets. This exercises actual layer copy streams, without model/NCCL credit.
"""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import sys


def validate_settings(plan):
    assert plan['connections'] in (8,32) and plan['physical_gpu']==3
    assert plan['worker_seconds']==600 and plan['host_bound_GiB']==64
    return plan


@contextmanager
def packet_profile(torch,stage_class,memory):
    originals=[];samples=[]
    try:
        for phase in ('forward','backward'):
            original=getattr(stage_class,phase);local=phase in vars(stage_class)
            def measured(stage,*args,_phase=phase,_original=original,**kwargs):
                first=torch.cuda.Event(enable_timing=True);last=torch.cuda.Event(enable_timing=True)
                first.record()
                result=_original(stage,*args,**kwargs)
                last.record()
                samples.append(dict(repetition=memory.ACTIVE.execution.repetition,
                    document=stage.layers[0].values.document,phase=_phase,
                    start=args[1] if _phase=='forward' else args[0],events=(first,last)))
                return result
            originals.append((phase,original,local,measured));setattr(stage_class,phase,measured)
        yield samples
    finally:
        for phase,original,local,measured in reversed(originals):
            assert getattr(stage_class,phase) is measured
            if local:setattr(stage_class,phase,original)
            else:delattr(stage_class,phase)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();plan=validate_settings(json.loads(args.plan.read_text()))
    for name,digest in plan['source_sha256'].items():
        with Path(name).open('rb') as f:
            assert hashlib.file_digest(f,'sha256').hexdigest()==digest,name
    assert 'torch' not in sys.modules
    if os.environ.get('LARGE_SFT_STAGE_CONNECTIONS_READY')!=str(plan['connections']):
        env={**os.environ,'CUDA_DEVICE_MAX_CONNECTIONS':str(plan['connections']),
            'CUDA_DEVICE_MAX_COPY_CONNECTIONS':str(plan['connections']),
            'LARGE_SFT_STAGE_CONNECTIONS_READY':str(plan['connections']),
            'LARGE_SFT_STAGE_CONNECTIONS_PID':str(os.getpid())}
        os.execve(sys.executable,[sys.executable,str(Path(__file__).resolve()),
            '--plan',str(args.plan),'--output',str(args.output)],env)
    assert os.getpid()==int(os.environ['LARGE_SFT_STAGE_CONNECTIONS_PID'])
    import torch
    from cuda.bindings import driver
    import large_sft_cached_stage_memory_probe as worker
    from large_sft_work_queue_control_probe import context_resources
    assert not torch.cuda.is_initialized()
    assert all(os.environ[k]==str(plan['connections']) for k in ('CUDA_DEVICE_MAX_CONNECTIONS','CUDA_DEVICE_MAX_COPY_CONNECTIONS'))
    worker.validate_plan(plan)
    with packet_profile(torch,worker.parent.parent.mixed.Stage,worker.parent.memory) as samples:
        worker.run(plan,args.output)
    totals=(32140,32101,32212,32142,32078,32157)
    expected={(r,d,p,s) for r in (0,1) for d,total in enumerate(totals)
        for p in ('forward','backward') for s in range(0,total,1024)}
    assert len(samples)==768 and {(s['repetition'],s['document'],s['phase'],s['start']) for s in samples}==expected
    rows=[]
    for sample in samples:
        first,last=sample['events'];assert first.query() and last.query()
        rows.append({**{k:v for k,v in sample.items() if k!='events'},'CUDA_stream_span_seconds':first.elapsed_time(last)/1000})
    report=worker.base.read(args.output/'result.json');assert report['complete'] and report['passed']
    report['connection_packet_profile']=dict(connections=plan['connections'],samples=rows,
        context_workqueue_resources=context_resources(torch,[3],driver),original_PID_preserved=os.getpid(),
        environment={k:os.environ[k] for k in ('CUDA_DEVICE_MAX_CONNECTIONS','CUDA_DEVICE_MAX_COPY_CONNECTIONS')},
        methods_restored=True,actual_SFT_FLOPs_credited=0,scope=__doc__)
    worker.base.write(args.output/'result.json',report)


if __name__=='__main__':main()
