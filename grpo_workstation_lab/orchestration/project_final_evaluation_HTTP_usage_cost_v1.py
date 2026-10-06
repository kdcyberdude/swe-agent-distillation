"""ROOT-only, repeat-free usage projection of the eight immutable saved episodes."""
import argparse
import hashlib
import json
import time
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]
RESULT = LAB / 'experiments/PAIRINTERNALFINALBOOT3B/result.json'
RESULT_SHA = 'dbdfa91ce0f17aa98e668095e1781937cc461ef681025d6bf8991010d074ba9a'
KINDS = ('agent', 'frozen_compactor')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def empty_usage():
    return dict(HTTP_calls=0, prompt_tokens=0, completion_tokens=0, total_tokens=0,
                maximum_combined_tokens=0)


def project_attempt(episode):
    path = Path(episode['output_directory']) / 'actual_http_calls.jsonl'
    expected_sha = episode['raw_source_sha256'][str(path)]
    require(path.stat().st_size <= 8 * 1024 * 1024, 'Saved HTTP ledger size exceeds bound')
    totals = {kind: empty_usage() for kind in KINDS}
    rows, ids = [], []
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for raw in stream:
            require(raw.endswith(b'\n'), 'Incomplete HTTP log line')
            digest.update(raw)
            row = json.loads(raw)
            kind = row.get('request_kind')
            require(kind in KINDS and row.get('http_status') == 200
                    and 'error_type' not in row, 'Unknown/failed HTTP row')
            response = json.loads(row['response_body_utf8'])
            identity, usage = response['id'], response['usage']
            require(isinstance(identity, str) and identity not in ids, 'Duplicate/missing response ID')
            values = {key: usage[key] for key in ('prompt_tokens', 'completion_tokens', 'total_tokens')}
            require(all(type(value) is int and value >= 0 for value in values.values()), 'Invalid usage counts')
            require(values['prompt_tokens'] + values['completion_tokens'] == values['total_tokens']
                    and values['total_tokens'] <= 32768, 'Usage sum/combined ceiling differs')
            total = totals[kind]
            total['HTTP_calls'] += 1
            for key, value in values.items(): total[key] += value
            total['maximum_combined_tokens'] = max(total['maximum_combined_tokens'], values['total_tokens'])
            projected = {'request_kind': kind, 'response_id': identity, 'usage': values}
            for key in ('time_ns', 'started_at', 'elapsed_seconds', 'duration_seconds'):
                if key in row:
                    require(isinstance(row[key], (str, int, float)), 'Non-scalar timestamp/duration')
                    projected[key] = row[key]
            rows.append(projected)
            ids.append(identity)
    require(digest.hexdigest() == expected_sha, 'Saved HTTP ledger hash differs')
    require(sorted(ids) == sorted(episode['request_ids']), 'HTTP IDs differ from exact saved episode')
    require(totals['agent']['HTTP_calls'] == episode['all_agent_calls']
            and totals['agent']['completion_tokens'] == episode['all_agent_actions'],
            'Agent call/action counts differ from exact saved episode')
    return {'rollout_index': episode['rollout_index'], 'arm': episode['arm'],
            'task_number': episode['task_number'], 'source': {'path': str(path), 'sha256': expected_sha},
            'usage_by_request_kind': totals, 'projected_HTTP_rows': rows,
            'actual_compactions': episode['actual_compactions'],
            'recovered_without_generation': episode.get('recovered_without_generation', False)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    started = time.monotonic()
    require(not args.output.exists(), 'Projection output already exists')
    raw = RESULT.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == RESULT_SHA, 'Final result metadata changed')
    result = json.loads(raw)
    episodes = result['episodes']
    require(result['status'] == 'complete_capture' and result['terminal_attempts'] == 8
            and result['retry_count'] == 0 and [e['rollout_index'] for e in episodes] == list(range(8)),
            'Exact final eight-episode scope required')
    base = LAB / 'experiments/PAIRINTERNALFINALBOOT3A/group'
    paths = [Path(e['output_directory']) / 'actual_http_calls.jsonl' for e in episodes]
    require(all(p.resolve().parent.parent == base.resolve() and not p.is_symlink() for p in paths),
            'Final saved ledger path differs')
    require(sum(p.stat().st_size for p in paths) <= 32 * 1024 * 1024, 'Aggregate ledger bound exceeded')
    attempts = [project_attempt(e) for e in episodes]
    total = {kind: empty_usage() for kind in KINDS}
    for attempt in attempts:
        for kind in KINDS:
            for key, value in attempt['usage_by_request_kind'][kind].items():
                if key == 'maximum_combined_tokens': total[kind][key] = max(total[kind][key], value)
                else: total[kind][key] += value
    require(total['agent']['HTTP_calls'] == 178 and total['agent']['completion_tokens'] == 125949,
            'Final evaluation aggregate scope differs')
    value = {'kind': 'ROOT_actual_final_eight_evaluation_HTTP_usage_cost_projection_v1',
        'status': 'pass', 'result': {'path': str(RESULT), 'sha256': RESULT_SHA},
        'helper': {'path': str(Path(__file__).resolve()),
                   'sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
        'attempts': attempts, 'usage_by_request_kind': total,
        'all8_original_attempts_retained': True, 'source_hashes_exact': True,
        'all_HTTP_rows_have_usage': True, 'all_HTTP_combined_tokens_at_most32768': True,
        'HTTP_duration_available': any('elapsed_seconds' in row or 'duration_seconds' in row
            for attempt in attempts for row in attempt['projected_HTTP_rows']),
        'no_generation_or_HTTP_or_GPU_actions': True, 'no_raw_source_writes': True,
        'request_prompt_response_bodies_or_token_arrays_emitted': False,
        'CPU_projection_seconds': time.monotonic() - started}
    with args.output.open('x') as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'status': 'pass', 'output': str(args.output),
                      'usage_by_request_kind': total, 'CPU_projection_seconds': value['CPU_projection_seconds']}))


if __name__ == '__main__':
    main()
