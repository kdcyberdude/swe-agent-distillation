"""Admit a bounded host descriptor budget before the unchanged native ADK runner."""
import argparse
import json
from pathlib import Path
import resource
import runpy

LIMIT = 4096


def admit(spec):
    batch = spec['batch_size_per_gpu']
    batches = spec.get('batch_sizes_per_gpu', [batch]*6)
    if len(batches) != 6 or any(type(n) is not int or not 1 <= n <= batch for n in batches):
        raise ValueError('Require six actor batch sizes within the native sequence limit')
    lanes = sum(batches)
    # One held CLI log and two transient Popen error-pipe descriptors per lane.
    # File-copy source/destination descriptors precede that lane's CLI log.
    required = 3*lanes + 256
    if required > LIMIT:
        raise ValueError('Actor launch descriptor demand exceeds the bounded4096 budget')
    before = resource.getrlimit(resource.RLIMIT_NOFILE)
    if before[1] != resource.RLIM_INFINITY and before[1] < LIMIT:
        raise ValueError('Inherited hard descriptor limit cannot admit4096')
    resource.setrlimit(resource.RLIMIT_NOFILE, (LIMIT, before[1]))
    after = resource.getrlimit(resource.RLIMIT_NOFILE)
    assert after == (LIMIT, before[1])
    return dict(actor_lanes=lanes, descriptor_demand_bound=required, soft_limit=LIMIT,
        before=list(before), after=list(after),
        scope='Per-worker host soft limit only; inherited hard and host/queue/container settings unchanged. '
            'No file-error masking, retry, lane reduction, task/model/kernel or GPU-memory guard change.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    proof = admit(json.loads(args.spec.read_text()))
    with (args.output.parent/'descriptor_admission.json').open('x') as stream:
        stream.write(json.dumps(proof, indent=2)+'\n')
    runpy.run_module('inference_adk_qat_shared_git_adk', run_name='__main__')


if __name__ == '__main__':
    main()
