"""Reuse the closed collection reader for actual TRAIN8 epoch1."""
import argparse
import json
import os
from pathlib import Path
import resource
import signal
from types import FunctionType

prior = __import__('baseline32k-large-grpo-cycle-graph-data-v5')
JOB = prior.ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-large-grpo-TRAIN8-collection-v7'
original = prior.build
build = FunctionType(original.__code__, dict(original.__globals__, JOB=JOB),
    original.__name__, original.__defaults__, original.__closure__)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--closed-job', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.run:
        prior.require(os.sched_getaffinity(0) == {46}
            and os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU46 and empty CUDA required')
        resource.setrlimit(resource.RLIMIT_AS, (512*2**20, 512*2**20))
        resource.setrlimit(resource.RLIMIT_CPU, (60, 60)); signal.alarm(60)
        result = build(args.closed_job)
        result.update(schema='baseline32k_large_GRPO_closed_collection_graphs_v7',
            CPU_affinity=[46], source_sha256=prior.sha(__file__),
            unchanged_reader_source=dict(path=prior.__file__, sha256=prior.sha(prior.__file__)))
        with args.output.open('x') as stream:
            json.dump(result, stream, allow_nan=False, separators=(',', ':')); stream.write('\n')
        print(json.dumps(dict(output=str(args.output), sha256=prior.sha(args.output),
            bytes=args.output.stat().st_size, CPU_seconds=result['CPU_seconds'])))
    else:
        print('{"default_off":true,"GPU_Docker_framework_calls":0,"active_payloads_read":0}')
