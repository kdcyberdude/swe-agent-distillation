"""Read the closed best-run scheduler geometry; never infer kernel acceptance."""
import hashlib
import json
import os
from pathlib import Path
import resource

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


if __name__ == '__main__':
    resource.setrlimit(resource.RLIMIT_AS, (2 * 2**30, 2 * 2**30))
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    first = read(HERE / 'first_principles_v356.json')
    window = first['occupancy']['window']
    begin, end = (window[k] * 1e9 for k in ('start_monotonic', 'end_monotonic'))
    original = HERE / 'mtp4_M32_mem95_state15_v312/per_gpu_work_v314.json'
    accounting = read(original)
    reports = []
    for rank in accounting['per_gpu']:
        path = Path(rank['source'])
        assert sha(path) == rank['sha256']
        totals = {group: dict(steps=0, requests=0, queries=0, uncached_prefill_tokens=0,
            sampled_tokens=0, non_useful_scheduled_queries=0) for group in ('all', 'decode_only')}
        with path.open() as stream:
            for line in stream:
                if not line.strip('\x00\n '):
                    continue
                row = json.loads(line)
                if row['type'] != 'step' or not begin <= row['start_ns'] <= row['end_ns'] <= end:
                    continue
                assert not row['invalid_requests']
                for group in ('all', 'decode_only'):
                    if group == 'decode_only' and row['uncached_prefill_tokens']:
                        continue
                    totals[group]['steps'] += 1
                    for key in totals[group]:
                        if key != 'steps':
                            totals[group][key] += row[key]
        for values in totals.values():
            scheduled = values['queries'] + values['non_useful_scheduled_queries']
            values['uncredited_fraction_of_scheduled_slots'] = values['non_useful_scheduled_queries'] / scheduled if scheduled else None
            values['emitted_tokens_per_scheduled_request'] = values['sampled_tokens'] / values['requests'] if values['requests'] else None
        reports.append(dict(rank=rank['rank'], source=str(path), sha256=rank['sha256'], totals=totals))
    result = dict(passed=True, source_sha256=sha(Path(__file__)),
        accounting_sha256=sha(original), window=window, per_gpu=reports,
        scope='Fully contained scheduler records only. Uncredited slots include padding, optimistic '
            'positions, unused/invalid/stopped work and rejection. These are not physically executed '
            'queries, draft acceptance probabilities, weighted FLOPs, time or an MFU ceiling. '
            'Use only to prioritize a measured native draft-depth/packing investigation; no run admitted.')
    with (HERE / 'speculation_geometry_v377.json').open('x') as stream:
        stream.write(json.dumps(result, indent=2) + '\n')
    print(json.dumps([dict(rank=r['rank'], all=r['totals']['all'], decode=r['totals']['decode_only']) for r in reports]))
