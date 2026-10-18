"""Repeat the finite canary with a one-connection sensitivity control.

Query the actual context's workqueue configuration after the unchanged packet
checks. A negative result without a sensitive control cannot rule out aliasing
in NCCL, copy operations or other dependency patterns.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

try:
    from . import large_sft_work_queue_probe as parent
except ImportError:
    import large_sft_work_queue_probe as parent


def validate_plan(plan):
    assert plan['connections'] in (1,8,32)
    parent.validate_plan({**plan,'connections':8})
    return plan


def configured_environment(plan,current):
    validate_plan(plan)
    return {**current,'CUDA_DEVICE_MAX_CONNECTIONS':str(plan['connections']),
        'CUDA_DEVICE_MAX_COPY_CONNECTIONS':str(plan['connections']),
        'LARGE_SFT_WORK_QUEUE_READY':str(plan['connections']),
        'LARGE_SFT_WORK_QUEUE_PID':str(os.getpid())}


def context_resources(torch,cards,driver):
    records=[];previous=torch.cuda.current_device()
    try:
        for card in cards:
            torch.cuda.set_device(card)
            status,context=driver.cuCtxGetCurrent()
            assert status==driver.CUresult.CUDA_SUCCESS
            status,resource=driver.cuCtxGetDevResource(context,
                driver.CUdevResourceType.CU_DEV_RESOURCE_TYPE_WORKQUEUE_CONFIG)
            record=dict(physical_gpu=card,status=int(status))
            if status==driver.CUresult.CUDA_SUCCESS:
                record.update(device=int(resource.wqConfig.device),
                    concurrency_limit=int(resource.wqConfig.wqConcurrencyLimit),
                    sharing_scope=int(resource.wqConfig.sharingScope))
            records.append(record)
    finally:
        torch.cuda.set_device(previous)
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();plan=validate_plan(json.loads(args.plan.read_text()))
    for name,digest in plan['source_sha256'].items():
        with Path(name).open('rb') as f:
            assert hashlib.file_digest(f,'sha256').hexdigest()==digest,name
    assert 'torch' not in sys.modules
    if os.environ.get('LARGE_SFT_WORK_QUEUE_READY')!=str(plan['connections']):
        os.execve(sys.executable,[sys.executable,str(Path(__file__).resolve()),
            '--plan',str(args.plan),'--output',str(args.output)],
            configured_environment(plan,os.environ))
    parent.run(plan,args.output)
    import torch
    from cuda.bindings import driver
    report=json.loads((args.output/'result.json').read_text())
    report['context_workqueue_resources']=context_resources(torch,plan['physical_gpus'],driver)
    report['sensitivity_control']=plan['connections']==1
    report['training_causality_proven']=False
    parent.write(args.output/'result.json',report)


if __name__=='__main__':main()
