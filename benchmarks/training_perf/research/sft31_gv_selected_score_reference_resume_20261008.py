"""Default-off CPU selected-column QK attribution; no normalization claim."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import signal
import struct
import sys
import time


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"status":"DEFAULT_OFF","payload_reads":0,"GPU_calls":0}')
        return
    began = time.monotonic()
    plan = json.loads(args.plan.read_text())
    assert plan['CPU_admitted'] is True and not args.output.exists()
    assert sorted(os.sched_getaffinity(0)) == [40, 41]
    resource.setrlimit(resource.RLIMIT_AS, (2 * 2**30, 2 * 2**30))
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('110s CPU score attribution')))
    signal.setitimer(signal.ITIMER_REAL, 110)
    for path, digest in plan['source_sha256'].items():
        assert sha(path) == digest, path
    assert json.loads(Path(plan['qualified_readout']).read_text())['status'] == 'BASELINES_REPRODUCED_SCALAR_HYBRIDS_ASSESSED'
    import numpy as np

    def tensor(path, name, dtype, shape):
        with Path(path).open('rb') as f:
            length = struct.unpack('<Q', f.read(8))[0]
            assert 0 < length < 2**20
            header = json.loads(f.read(length))
        item = header[name]
        assert item['dtype'] == dtype and item['shape'] == shape
        first, last = item['data_offsets']
        width = 2 if dtype == 'BF16' else 4
        assert last - first == math.prod(shape) * width
        return np.memmap(path, mode='r', dtype='<u2' if dtype == 'BF16' else '<f4', offset=8 + length + first, shape=shape)

    def bf16(x):
        assert not np.any((x & 0x7f80) == 0x7f80)
        return (x.astype(np.uint32) << 16).view(np.float32).astype(np.float64)

    keys = [0, 568, 996, 2046]
    query = tensor(plan['operands'], 'attention.Q', 'BF16', [1, 32, 2047, 512])
    key = bf16(tensor(plan['operands'], 'attention.K', 'BF16', [1, 4, 2047, 512])[0, 1, keys])
    recorded = {arm: tensor(plan['proof'], arm + '_scores_selected_F32', 'F32', [8, 2047, 4]) for arm in ('control', 'tc')}
    errors = {arm: [] for arm in recorded}
    fsum_checks = []
    for head in range(8):
        q = bf16(query[0, head + 8])
        reference = q @ key.T
        for slot, k in enumerate(keys):
            exact = math.fsum(float(a) * float(b) for a, b in zip(q[k], key[slot], strict=True))
            discrepancy = abs(float(reference[k, slot]) - exact)
            assert discrepancy <= 1e-12  # Fixed before any retained arithmetic assessment.
            fsum_checks.append(dict(head=head + 8, query=k, key=k, discrepancy=discrepancy))
            for arm in recorded:
                actual = recorded[arm][head, k:, slot].astype(np.float64)
                assert np.isfinite(actual).all()
                errors[arm].append(actual - reference[k:, slot])
    metrics = {}
    for arm, pieces in errors.items():
        error = np.concatenate(pieces)
        metrics[arm] = dict(allowed_elements=int(error.size), signed_mean=float(error.mean()), RMS=float(np.sqrt(np.mean(error * error))), max_abs=float(np.max(np.abs(error))), absolute_error_percentiles=dict(zip(('p50', 'p95', 'p99'), map(float, np.percentile(np.abs(error), [50, 95, 99])))))
    assert not any(name in sys.modules for name in ('torch', 'vllm', 'triton', 'transformers'))
    result = dict(schema='sft31_selected_QK_FP64_attribution_v1', status='SELECTED_QK_REFERENCE_ASSESSED', plan_sha256=sha(args.plan), source_sha256=plan['source_sha256'], fixed_keys=keys, fixed_heads=list(range(8, 16)), metrics=metrics, FP64_fsum_checks=fsum_checks, normalization_isolated=False, full_VJP_qualified=False, performance_qualified=False, quality_qualified=False, automatic_promotion=False, scope='Original represented BF16 Q/K, only four selected causal score columns. FP64 dot reference checked against32math.fsum scalars. No full score matrix, denominator or probability-path attribution.', CPU_resources=dict(affinity=sorted(os.sched_getaffinity(0)), seconds=time.monotonic()-began, peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024, GPU_calls=0))
    assert result['CPU_resources']['seconds'] <= 110 and result['CPU_resources']['peak_RSS_bytes'] <= 2 * 2**30
    with args.output.open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write('\n')
    print(json.dumps(dict(status=result['status'], metrics=metrics, CPU_resources=result['CPU_resources'])))


if __name__ == '__main__':
    main()
