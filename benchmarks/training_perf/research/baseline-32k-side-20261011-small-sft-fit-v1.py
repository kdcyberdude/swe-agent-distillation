"""Bounded native small-SFT long-context fit gate; not a sustained baseline."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[3]
PERF = ROOT / 'benchmarks/training_perf'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"default_off":true,"framework_imports":0,"GPU_calls":0}')
        return
    plan = json.loads(args.plan.read_text())
    assert plan['admitted'] is True and plan['recipe'] == 'small_sft'
    assert os.environ['CUDA_VISIBLE_DEVICES'] == plan['gpu_uuid']
    assert len(os.sched_getaffinity(0)) == 4
    for name, digest in plan['source_sha256'].items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest, name
    assert args.output is not None and not args.output.exists()
    args.output.mkdir()
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('300s fit gate')))
    signal.alarm(300)
    began = time.monotonic()
    sys.path.insert(0, str(PERF))
    import torch
    assert torch.version.git_version == 'cf30153c4c131c8164ee7798e5022d810682e2cb'
    assert torch.cuda.device_count() == 1
    assert str(torch.cuda.get_device_properties(0).uuid).removeprefix('GPU-') == plan['gpu_uuid'].removeprefix('GPU-')
    torch.cuda.set_per_process_memory_fraction(22 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    from telemetry import Sampler
    sampler = Sampler(args.output / 'telemetry.csv', [plan['gpu_uuid']])
    spec = importlib.util.spec_from_file_location('native_sft_fit', PERF / 'sft.py')
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    sys.argv = [str(PERF / 'sft.py'), '--model', 'e2b', '--inputs', plan['inputs'],
        '--output', str(args.output), '--repeats', '1', '--trajectory',
        '--attention', 'sdpa', '--activation-storage', 'gpu', '--checkpoint-cache', 'none']
    try:
        worker.main()
    except BaseException as error:
        (args.output / 'failure.json').write_text(json.dumps(dict(
            type=type(error).__name__, message=str(error), traceback=traceback.format_exception(error),
            seconds=time.monotonic()-began, memory_stats=torch.cuda.memory_stats(),
            sustained_baseline=False), indent=2)+'\n')
        raise
    finally:
        sampler.close()
        signal.alarm(0)


if __name__ == '__main__':
    main()
