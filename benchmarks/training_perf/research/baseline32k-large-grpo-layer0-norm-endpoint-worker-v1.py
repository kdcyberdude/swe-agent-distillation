"""Original all-six lease ingress; one tiny GPU1 normalization endpoint screen."""
import argparse
import os
from pathlib import Path
import signal
import sys
import time
from types import FunctionType
import uuid

HERE=Path(__file__).resolve().parent
old=__import__('baseline32k-large-attention-fused-op-numerical-worker-v1')
operation=__import__('baseline32k-large-grpo-layer0-norm-endpoint-operation-v1')
ROOT,native,require,read,write,sha=old.ROOT,old.native,old.require,old.read,old.write,old.sha
PREFIX='baseline32k-large-grpo-layer0-norm-endpoint-'
ENTRY=Path(__file__).resolve();PREP=HERE/(PREFIX+'PREP-v1.json');AP=HERE/(PREFIX+'admitted-v1.json')
EXECUTION=dict(reserved_gpus=list(range(6)),active_compute_physical_gpu=1,worker_seconds=30,
    controller_seconds=40,queue_seconds=45,cpu_threads=4,host_RAM_bytes=4*2**30,
    GPU_peak_reserved_bytes=2*2**30,output_reserve_bytes=2**20,model_reads=0,backward_steps=0,
    CUBLAS_WORKSPACE_CONFIG=':4096:8',allocator='default',numerical_qualified=False)
def validate_plan(prep,plan):
    require(prep['default_off'] is True and prep['dispatch_allowed'] is False
        and plan['default_off'] is False and plan['dispatch_allowed'] is True
        and set(plan)==set(prep)|{'root_admission'}
        and all(plan[k]==v for k,v in prep.items() if k not in ('default_off','dispatch_allowed')),
        'Exact protected retained input/source/policy/resources; held PREP cannot run')
    require(plan['reserved_gpus']==list(range(6)) and plan['active_compute_physical_gpu']==1
        and plan['physical6_excluded'] is True and len(set(plan['GPU_UUIDs']))==len(plan['GPU_UUIDs'])==6
        and plan['execution']==EXECUTION and plan['timeout_seconds']==45 and plan['policy']==operation.POLICY,
        'One actual rank1 RTX5090 operation; all six reserved, physical6 excluded')
    review=plan['root_admission'];require(set(review)=={'review','attempt_id','admitted'} and review['admitted'] is True
        and uuid.UUID(hex=review['attempt_id']).hex==review['attempt_id'],'Actual root review/attempt')
    return plan
scope=dict(vars(native),PREP=PREP,AP=AP,validate_plan=validate_plan)
admission=FunctionType(native.admission.__code__,scope,'admission')
queue_sources=FunctionType(native.queue_sources.__code__,scope,'queue_sources')
identity_gate=FunctionType(old.identity_gate.__code__,dict(old.identity_gate.__globals__,AP=AP,queue_sources=queue_sources),'identity_gate')
def run(plan,output):
    require(os.environ.get('CUDA_VISIBLE_DEVICES')==plan['GPU_UUIDs'][1]
        and os.environ.get('CUBLAS_WORKSPACE_CONFIG')==':4096:8'
        and not os.environ.get('PYTORCH_ALLOC_CONF') and not os.environ.get('PYTORCH_CUDA_ALLOC_CONF'),
        'Actual single physicalGPU1 and default allocator')
    signal.signal(signal.SIGALRM,lambda *_: (_ for _ in ()).throw(TimeoutError('30s norm endpoint deadline')));signal.alarm(30)
    sys.path[:0]=[str(HERE),str(HERE.parent)]
    import pm_sft_pcie_controller_v1 as base
    descriptors=base.inherited_leases(base.LAB,plan['GPU_UUIDs']);require(len(descriptors)==7,'Allsix actual inherited exclusive leases')
    deadline=time.monotonic()+2
    while not (output/'worker.launch.json').exists():
        require(time.monotonic()<deadline,'Actual child launch publication');time.sleep(.005)
    identity_gate(plan,output,read(output/'worker.launch.json'),read(output.parent/'launch.json'),read(output.parent/'job.json'),
        os.getpid(),os.getppid(),[x.decode() for x in Path('/proc/self/cmdline').read_bytes().split(b'\0')[:-1]],
        Path('/proc/sys/kernel/random/boot_id').read_text().strip())
    fixture=plan['fixture'];require(sha(fixture['path'])==fixture['sha256'],'Frozen retained CPU fixture')
    import torch
    require(Path(torch.__file__).resolve()==ROOT/'benchmarks/.venv/lib/python3.12/site-packages/torch/__init__.py'
        and torch.cuda.device_count()==1 and torch.cuda.get_device_capability(0)==(12,0)
        and str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix('gpu-')==plan['GPU_UUIDs'][1].lower().removeprefix('gpu-'),
        'Pinned actual RTX5090 GPU1/Torch; no GPU6')
    torch.cuda.set_device(0);torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.cuda.set_per_process_memory_fraction(2*2**30/torch.cuda.get_device_properties(0).total_memory,0)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
    began=time.monotonic();receipt=dict(passed=False,PID=os.getpid(),root_attempt=plan['root_admission']['attempt_id'],
        GPU_UUID=plan['GPU_UUIDs'][1],physical_gpu=1,fixture=fixture,execution=EXECUTION,policy=operation.POLICY,
        optimizer_steps=0,new_rollouts=0,numerical_qualified=False,wholemodel_q_cause_proved=False,useful_MFU=None)
    try:
        with torch.no_grad():result=operation.run(torch,read(fixture['path']),enabled=True)
        write(output/'norm-endpoints.json',result)
        receipt.update(passed=True,endpoint_screen_pass=result['endpoint_screen_pass'],
            completed_endpoint_labels=list(result['endpoints']),endpoint_result=dict(path=str(output/'norm-endpoints.json'),sha256=sha(output/'norm-endpoints.json')))
    except BaseException as error:
        receipt['error']=type(error).__name__+': '+str(error);raise
    finally:
        receipt.update(seconds=time.monotonic()-began,peak_reserved_bytes=torch.cuda.max_memory_reserved(0))
        write(output/'worker.result.json',receipt)
        signal.alarm(0)
def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true')
    parser.add_argument('--plan',type=Path);parser.add_argument('--output',type=Path);args=parser.parse_args()
    if not args.run:print('{"default_off":true,"GPU_calls":0,"framework_imports":0}');return
    require(args.plan==AP and args.output is not None,'One original admitted endpoint output')
    run(admission(args.plan),args.output.resolve())
if __name__=='__main__':main()
