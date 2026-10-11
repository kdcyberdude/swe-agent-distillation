"""Default-off exact CPU oracle for the two remaining local repair outliers."""
import argparse
from decimal import Decimal
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import signal
import time

HERE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(plan_path, output):
    plan = json.loads(plan_path.read_text())
    assert plan['schema'] == 'root_remaining_local_exact_oracle_v1' and plan['admitted'] is True
    assert sorted(os.sched_getaffinity(0)) == [43] and not output.exists()
    for path, digest in plan['source_sha256'].items():
        assert sha(path) == digest, path
    resource.setrlimit(resource.RLIMIT_AS, (512 * 2**20, 512 * 2**20))
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('120s oracle bound')))
    signal.alarm(120)
    began = time.monotonic()
    spec = importlib.util.spec_from_file_location('exact_scalar_math', HERE / 'grpo-fullcycle-small-default-20261011-local-scalar-oracle-v1.py')
    exact = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(exact)
    # Equal logits and represented integer operands have known exact derivatives.
    contribution = exact.scalar_contribution('gK', [(1, 0)], [(1, 0)],
        {0: [(0, 0)], 1: [(0, 0)]}, {0: [(0, 0)], 1: [(1, 0)]}, 0, 0)
    assert contribution[0] <= Decimal('-.25') <= contribution[1]
    original = json.loads(Path(plan['original_result']).read_text())
    repaired = json.loads(Path(plan['repaired_result']).read_text())
    reads = exact.Inputs(plan, original)
    candidate_fd = os.open(plan['candidate_fixture']['path'], os.O_RDONLY | os.O_NOFOLLOW)
    try:
        st = os.fstat(candidate_fd)
        assert exact.identity(st) == plan['candidate_fixture']['closed_identity']
        prefix = os.pread(candidate_fd, 8, 0)
        length = int.from_bytes(prefix, 'little')
        assert 0 < length <= 65528
        raw = os.pread(candidate_fd, length, 8)
        assert len(raw) == length and hashlib.sha256(prefix+raw).hexdigest() == plan['candidate_fixture']['header_sha256']
        header = json.loads(raw)
        assert header['gK']['dtype'] == 'BF16' and header['gK']['shape'] == [1, 1, 32768, 256]
        cases = []
        rows = original['incoming_support_rows']
        for outlier in repaired['metrics']['gK']['worst16_coordinate_budget_ratios']:
            if outlier['error_over_budget'] <= 1:
                continue
            index = outlier['index']
            assert index in ([0, 0, 30, 33], [0, 0, 810, 64])
            target, feature = index[-2:]
            participating = [row for row in rows if max(0, row-511) <= target <= row]
            first, stop = max(0, min(participating)-511), max(participating)+1
            keys, values = reads.block('input.K', first, stop), reads.block('input.V', first, stop)
            truth = exact.ZERO
            for row in participating:
                support = range(max(0, row-511), row+1)
                for head in range(8):
                    query = [exact.bf16(x) for x in reads.tensor('input.Q', (head*32768+row)*256, 256)]
                    incoming = [exact.bf16(x) for x in reads.tensor('input.sparse_gY', (rows.index(row)*8+head)*256, 256)]
                    truth = exact.add(truth, exact.scalar_contribution('gK', query, incoming,
                        {key: keys[key] for key in support}, {key: values[key] for key in support}, target, feature))
            offset = length+8+header['gK']['data_offsets'][0]+2*(target*256+feature)
            raw = os.pread(candidate_fd, 2, offset)
            assert len(raw) == 2 and exact.identity(os.fstat(candidate_fd)) == plan['candidate_fixture']['closed_identity']
            candidate = exact.dyadic(*exact.bf16(int.from_bytes(raw, 'little')))
            assert candidate[0] == candidate[1] and float(candidate[0]) == outlier['actual']
            native = exact.dyadic(*exact.bf16(reads.tensor('native.gK', target*256+feature, 1)[0]))
            budget = Decimal.from_float(outlier['coordinate_budget'])
            width = exact.UP.subtract(truth[1], truth[0])
            assert width <= exact.DOWN.multiply(budget, Decimal('.001'))
            arms = {}
            for name, value in [('candidate', candidate[0]), ('native', native[0]),
                ('reference32', Decimal.from_float(outlier['reference32'])),
                ('alternate32', Decimal.from_float(outlier['alternate32']))]:
                low, high = exact.interval_distance(value, truth)
                arms[name] = dict(exact_represented_value=str(value), error_lower=str(low), error_upper=str(high),
                    certified_strict_pass=high <= budget, certified_strict_failure=low > budget)
            cases.append(dict(index=index, participating_queries=participating, truth_interval=list(map(str, truth)),
                oracle_width=str(width), unchanged_original_budget=str(budget), arms=arms))
        assert len(cases) == 2
        result = dict(schema='root_remaining_local_exact_oracle_result_v1', cases=cases,
            elapsed_seconds=time.monotonic()-began, peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            original_slice_bytes=reads.bytes, slice_receipts=reads.slices, original_header_sha256=reads.header_sha256,
            candidate_coordinate_bytes=4, candidate_header_sha256=plan['candidate_fixture']['header_sha256'],
            source_sha256=plan['source_sha256'], plan_sha256=sha(plan_path), GPU_calls=0, framework_imports=0,
            scope='Two new local gK outliers only; no full-gradient/global/policy/training/cycle qualification.',
            full_numerical_qualified=False, fullcycle_qualified=False)
        with output.open('x') as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write('\n')
    finally:
        reads.close()
        os.close(candidate_fd)
        signal.alarm(0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.run:
        assert args.plan and args.output
        run(args.plan, args.output)
    else:
        print('{"default_off":true,"GPU_calls":0,"framework_imports":0}')
