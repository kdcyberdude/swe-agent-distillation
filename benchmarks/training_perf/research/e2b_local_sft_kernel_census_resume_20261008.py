"""Bounded kernel census of already admitted local SFT traces; CPU only."""
import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import resource
import signal
import time

from e2b_pointer_profile_readout_v2_resume_20261008 import trace_events, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    began = time.monotonic()
    resource.setrlimit(resource.RLIMIT_AS, (2 * 2**30, 2 * 2**30))
    def expired(*_):
        raise TimeoutError('Kernel census CPU120s budget')
    signal.signal(signal.SIGALRM, expired)
    signal.alarm(120)
    plan = json.loads(args.plan.read_text())
    assert plan['dispatch_admitted'] and len(os.sched_getaffinity(0)) == 2
    for path, digest in plan['source_sha256'].items():
        assert sha(path) == digest, path
    admitted = json.loads(Path(plan['admitted_readout']['path']).read_text())
    assert sha(plan['admitted_readout']['path']) == plan['admitted_readout']['sha256']
    assert admitted['status'] == 'SOURCE_AND_RESOURCE_ADMITTED_DIAGNOSTIC_PROFILE_READOUT'
    arms = {}
    for arm, spec in plan['traces'].items():
        assert sha(spec['path']) == spec['sha256'] == admitted['arms'][arm]['trace_sha256']
        groups = defaultdict(lambda: dict(events=0, kernel_sum_us=0.))
        count = 0
        for event in trace_events(spec['path']):
            if event.get('cat') != 'kernel' or event.get('ph') != 'X':
                continue
            assert event['args']['device'] == 0
            duration = event['dur']
            assert math.isfinite(duration) and duration >= 0
            count += 1
            row = groups[event['name']]
            row['events'] += 1
            row['kernel_sum_us'] += duration
        total = math.fsum(row['kernel_sum_us'] for row in groups.values())
        assert count == admitted['arms'][arm]['GPU']['kernel_events']
        assert math.isclose(total, admitted['arms'][arm]['GPU']['raw_kernel_sum_us'], rel_tol=1e-12)
        assert sha(spec['path']) == spec['sha256']
        arms[arm] = dict(kernel_events=count, kernel_sum_us=total,
            groups=sorted([dict(name=name, **row) for name, row in groups.items()],
                key=lambda row: -row['kernel_sum_us']))
    result = dict(status='ADMITTED_RAW_KERNEL_CENSUS_DIAGNOSTIC_ONLY', arms=arms,
        scope='Kernel names/counts/summed time only; no new CPU operator, source, dtype, criticalpath, bandwidth or speed qualification.',
        performance_qualified=False, automatic_promotion=False,
        CPU=dict(seconds=time.monotonic()-began, affinity=sorted(os.sched_getaffinity(0)),
            peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            GPU_calls=0, framework_imports=0), plan_sha256=sha(args.plan))
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
