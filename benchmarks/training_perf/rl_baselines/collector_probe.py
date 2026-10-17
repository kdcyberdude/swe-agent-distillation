"""Bounded six-card counter qualification; this is not a model benchmark."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from common import write


def run(plan, output):
    import ctypes
    import signal
    parent = os.getppid()
    if ctypes.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0) != 0 or os.getppid() != parent:
        raise RuntimeError('Cannot bind probe rank lifetime to torchrun')
    import torch
    import torch.distributed as dist
    rank = int(os.environ['LOCAL_RANK'])
    torch.set_num_threads(4)
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl')
    output.mkdir(parents=True, exist_ok=False)
    import gpt_attention
    write(output / 'gpt_attention_gate.json', dict(GPU=rank, cases=gpt_attention.qualify(torch, rank),
                                                 inference_only=True, learner_changed=False))
    root = Path(os.environ['RL_BASELINE_OUTPUT_ROOT'])
    a = torch.randn(1024, 1024, device=rank, dtype=torch.bfloat16)
    if rank == 0:
        write(root / 'measurement-request.json', dict(seconds=30))
    until = time.monotonic()+45
    while not (root / 'measurement-ready.json').exists():
        if time.monotonic() > until:
            raise TimeoutError('Counter qualification startup')
        time.sleep(.1)
    ready = json.loads((root / 'measurement-ready.json').read_text())
    if not ready['all_six_ready']:
        raise ValueError(ready)
    dist.barrier()
    begin = time.monotonic()
    # Create a CUDA owner after the collector froze its initial PID inventory.
    # Its ancestry must be admitted; an unrelated owner still fails closed.
    child = subprocess.Popen([sys.executable, '-c',
        'import torch,time; torch.cuda.set_device('+str(rank)+'); '
        'a=torch.ones(1,device="cuda"); time.sleep(10)'])
    while time.monotonic()-begin < 30:
        for _ in range(10):
            value = a @ a
        torch.cuda.synchronize()
        time.sleep(.02)
    end = time.monotonic()
    if child.wait(timeout=5) != 0:
        raise RuntimeError('Later owned CUDA child failed')
    write(output / 'result.json', dict(model='collector_qualification', passed=bool(torch.isfinite(value).all()),
        closed=True, rank=rank, gpu_uuid=str(torch.cuda.get_device_properties(rank).uuid),
        measurement_start=begin, measurement_end=end, model_benchmark=False,
        later_cuda_child_pid=child.pid))
    dist.barrier()
    dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(json.loads(args.plan.read_text()), args.output / ('rank'+os.environ['LOCAL_RANK']))
