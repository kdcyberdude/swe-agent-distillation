"""Reconcile scheduler-cap frequency and enclosing intervals on closed native runs."""
import hashlib
import json
from pathlib import Path
import resource
import signal

BASE = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def union(intervals):
    total = 0
    end = None
    for left, right in sorted(intervals):
        if end is None or left > end:
            total += right-left
        elif right > end:
            total += right-end
        end = right if end is None else max(end, right)
    return total


def inspect(depth):
    prep = BASE/f'preparation/native_MTP{depth}_P32768_CG640_mem97_wm3_fd_v502_cache'
    closed = read(prep/'closed_audit_v502_cache.json')
    report = read(prep/'per_gpu_work_v502_cache.json')
    assert closed['valid_short_screen'] and report['passed']
    window = read(Path(closed['run'])/'performance/window.json')
    begin, end = window['start_monotonic'], window['end_monotonic']
    assert end-begin == report['seconds'] == 120
    ranks = []
    for original in report['per_gpu']:
        path = Path(original['source'])
        assert sha(path) == original['sha256']
        intervals, cap_intervals = [], []
        count = caps = flops = cap_flops = prefill = sampled = 0
        with path.open() as stream:
            header = json.loads(next(stream))
            assert header['rank'] == original['rank']
            for line in stream:
                row = json.loads(line)
                left, right = row['start_ns']/1e9, row['end_ns']/1e9
                assert left <= right
                if right <= begin or left >= end:
                    continue
                assert not row['invalid_requests']
                if left < begin or right > end:
                    continue
                admitted = row['queries']+row['non_useful_scheduled_queries']
                assert type(admitted) is int and 0 <= admitted <= 32768
                count += 1
                flops += row['useful_matrix_flops']
                prefill += row['uncached_prefill_tokens']
                sampled += row['sampled_tokens']
                intervals.append((left, right))
                if admitted == 32768:
                    caps += 1
                    cap_flops += row['useful_matrix_flops']
                    cap_intervals.append((left, right))
        assert count == original['fully_contained_steps']
        assert caps == original['admitted_token_budget']['steps_at_cap']
        assert flops == original['lower_flops']
        assert prefill == original['uncached_prefill_tokens']
        assert sampled == original['sampled_tokens']
        ranks.append(dict(rank=header['rank'], source=str(path), sha256=original['sha256'],
            fully_contained_steps=count, steps_at_cap=caps, step_fraction_at_cap=caps/count,
            useful_flops=flops, useful_flops_at_cap=cap_flops,
            useful_flop_fraction_at_cap=cap_flops/flops,
            all_step_enclosing_union_seconds=union(intervals),
            cap_step_enclosing_union_seconds=union(cap_intervals),
            cap_step_enclosing_union_fraction_of_wall=union(cap_intervals)/(end-begin)))
    assert len(ranks) == 6 and {r['rank'] for r in ranks} == set(range(6))
    return dict(native_depth=depth, closed_audit_sha256=sha(prep/'closed_audit_v502_cache.json'),
        per_gpu_report_sha256=sha(prep/'per_gpu_work_v502_cache.json'), seconds=end-begin,
        total_steps=sum(r['fully_contained_steps'] for r in ranks),
        total_steps_at_cap=sum(r['steps_at_cap'] for r in ranks), per_gpu=ranks)


if __name__ == '__main__':
    signal.alarm(180)
    resource.setrlimit(resource.RLIMIT_AS, (512*2**20, 512*2**20))
    result = dict(passed=True, runs=[inspect(2), inspect(1)],
        source_sha256=sha(Path(__file__)),
        scope='Original fully contained native steps only; exact per-rank count, cap-count, useful '
              'FLOP, prefill and sampled-token conservation against the independent closed audits. '
              'Intervals enclose complete GPU steps and include observation/queue waits; their '
              'unions are not measured GPU kernel time, removable wall time or speedup bounds. '
              'A larger budget can alter future batching, activation/KV capacity and trajectories. '
              'No larger-budget GPU experiment, arithmetic change or quality promotion.')
    output = BASE/'preparation/scheduler_budget_review_v502_cache'
    output.mkdir(exist_ok=False)
    with (output/'analysis.json').open('x') as stream:
        stream.write(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result))
