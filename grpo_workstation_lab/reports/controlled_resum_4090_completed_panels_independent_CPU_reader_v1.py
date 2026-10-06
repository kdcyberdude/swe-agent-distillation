"""CPU-only assessment of the original fixed18; writes only after all18 are terminal."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / 'grpo_workstation_lab'
sys.path.insert(0, str(LAB / 'orchestration'))
sys.path.insert(0, str(ROOT / 'benchmarks'))
import read_controlled_resum_4090_panels_CPU_v2 as reader
from resum_context import ContextManager

ARMS = reader.ARMS
OUT = LAB / 'reports/controlled_resum_4090_completed_panels_independent_CPU_assessment_v1'


def sha_bytes(raw):
    return hashlib.sha256(raw).hexdigest()


def actual_http(row, pins):
    path = Path(row['output_directory']) / 'actual_http_calls.jsonl'
    totals = {role: {'calls': 0, 'successful_HTTP_responses': 0, 'prompt_tokens': 0,
        'completion_tokens': 0, 'maximum_actual_combined_tokens': 0,
        'maximum_prompt_plus_reserved_output': 0} for role in ('agent', 'frozen_compactor')}
    if not path.exists():
        reader.check(row['status'] in ('timeout', 'error') and not row['actual_HTTP_cost']['present'],
                     'Completed episode lacks actual HTTP evidence')
        return totals, []
    raw = path.read_bytes()
    pins[str(path.relative_to(ROOT))] = sha_bytes(raw)
    prefix = raw[:row['actual_HTTP_cost']['consumed_prefix_bytes']]
    reader.check(len(prefix.splitlines()) == row['actual_HTTP_cost']['consumed_complete_line_count'] and
                 sha_bytes(prefix) == row['actual_HTTP_cost']['consumed_prefix_sha256'],
                 'Terminal HTTP file differs from existing reader prefix')
    records = [json.loads(line) for line in prefix.splitlines()]
    joined = []
    for item in records:
        role = item['request_kind']
        reader.check(role in totals, 'Unclassified captured HTTP role')
        totals[role]['calls'] += 1
        if item.get('http_status') != 200:
            continue
        body_raw, response_raw = item['request_body_utf8'].encode(), item['response_body_utf8'].encode()
        reader.check(sha_bytes(body_raw) == item['request_body_sha256'] and
                     sha_bytes(response_raw) == item['response_body_sha256'], 'Raw HTTP digest changed')
        body, response = json.loads(body_raw), json.loads(response_raw)
        prompt, output = len(response['prompt_token_ids']), len(response['choices'][0]['token_ids'])
        usage = response['usage']
        reader.check((usage['prompt_tokens'], usage['completion_tokens'], usage['total_tokens']) ==
                     (prompt, output, prompt + output), 'HTTP usage and actual token-ID counts disagree')
        total = totals[role]
        total['successful_HTTP_responses'] += 1
        total['prompt_tokens'] += prompt
        total['completion_tokens'] += output
        total['maximum_actual_combined_tokens'] = max(total['maximum_actual_combined_tokens'], prompt + output)
        total['maximum_prompt_plus_reserved_output'] = max(total['maximum_prompt_plus_reserved_output'],
                                                          prompt + body['max_tokens'])
        reader.check(body['temperature'] == .6 and body['top_p'] == .95 and body['seed'] == 42,
                     'Fixed temperature/topP/seed changed')
        reader.check(body['top_k'] == (0 if role == 'agent' else 64), 'Actual role-specific topK changed')
        ceiling = 32768 if row['arm'] != 'append262k' or role == 'frozen_compactor' else 262144
        reader.check(prompt + body['max_tokens'] <= ceiling and output <= body['max_tokens'],
                     'Actual request/reservation exceeded its declared context')
        joined.append({'ordinal': item['ordinal'], 'role': role, 'body': body, 'response': response,
                       'prompt_tokens': prompt, 'completion_tokens': output})
    for role, total in totals.items():
        old = row['actual_HTTP_cost']['totals'][role]
        reader.check((total['calls'], total['successful_HTTP_responses'], total['prompt_tokens'],
                      total['completion_tokens'], total['maximum_prompt_plus_reserved_output']) ==
                     tuple(old[k] for k in ('HTTP_records', 'successful_HTTP_responses', 'prompt_tokens',
                                            'completion_tokens', 'maximum_prompt_plus_reserved_output')),
                     'Independent HTTP totals differ from the existing reader')
    return totals, joined


def summary_provenance(row, http, pins):
    if not row['accepted_compactions']:
        return []
    directory = Path(row['output_directory'])
    full = reader.load(directory / 'trajectory.json')['messages']
    events = [json.loads(line) for line in (directory / 'context_events.jsonl').read_text().splitlines()]
    events = [event for event in events if event['event'] == 'compaction']
    reader.check(len(events) == row['accepted_compactions'], 'Accepted compaction count differs')
    manager = ContextManager.__new__(ContextManager)
    manager.summary = ''
    begin, last_ordinal, result = 2, -1, []
    for event in events:
        end = event['source_end']
        expected = manager._summary_prompt(full, full[begin:end])
        matched = [h for h in http if h['role'] == 'frozen_compactor' and h['ordinal'] > last_ordinal and
                   h['body']['messages'] == expected and
                   h['response']['choices'][0]['message']['content'] == event['summary']]
        reader.check(len(matched) == 1, 'Accepted summary source/response does not join uniquely to HTTP')
        h = matched[0]
        following = next((x for x in http if x['ordinal'] > h['ordinal']), None)
        next_agent = next((x for x in http if x['ordinal'] > h['ordinal'] and x['role'] == 'agent'), None)
        contains = lambda x: bool(x and any(event['summary'] in str(m.get('content') or '')
                                            for m in x['body']['messages']))
        result.append({'source_begin_inclusive': begin, 'source_end_exclusive': end,
            'HTTP_ordinal': h['ordinal'], 'source_matches_frozen_6000_character_tool_bound_constructor': True,
            'source_content_sha256': sha_bytes(expected[-1]['content'].encode()),
            'summary_sha256': sha_bytes(event['summary'].encode()), 'summary': event['summary'],
            'prompt_tokens': h['prompt_tokens'], 'completion_tokens': h['completion_tokens'],
            'seconds_including_tokenization_and_validation': event['seconds'],
            'first_following_HTTP_ordinal': following['ordinal'] if following else None,
            'first_following_HTTP_role': following['role'] if following else None,
            'exact_summary_in_first_following_HTTP': contains(following),
            'next_agent_HTTP_ordinal': next_agent['ordinal'] if next_agent else None,
            'exact_summary_in_next_agent_HTTP': contains(next_agent)})
        begin, manager.summary, last_ordinal = end, event['summary'], h['ordinal']
    for name in ('trajectory.json', 'context_events.jsonl', 'context_requests.jsonl', 'context_stats.json'):
        path = directory / name
        pins[str(path.relative_to(ROOT))] = reader.digest(path)
    return result


def assess(final):
    panels = [reader.readout(n, final=final) for n in (1, 2, 3)]
    terminal = sum(p['terminal_cells'] for p in panels)
    if final:
        reader.check(terminal == 18, 'Final assessment requires all18 actual terminal cells')
    pins = {}
    for panel in panels:
        for path, sha in panel['source_sha256'].items():
            reader.check(path not in pins or pins[path] == sha, 'Source closure conflict')
            pins[path] = sha
    contract = LAB / 'configs/evaluation_contract_v2.json'
    roles = {task['instance_id']: role for role, clusters in reader.load(contract)['partitions'].items()
             for cluster in clusters for task in cluster['tasks']}
    index = reader.load(ROOT / 'benchmarks/task_ids.json')
    legacy = reader.load(ROOT / 'benchmarks/resum_task_splits.json')
    for path in (contract, ROOT / 'benchmarks/task_ids.json', ROOT / 'benchmarks/resum_task_splits.json',
                 ROOT / 'benchmarks/resum_context.py', Path(__file__)):
        pins[str(path.relative_to(ROOT))] = reader.digest(path)
    records = []
    for panel in panels:
        for row in panel['records']:
            item = dict(row, panel_number=panel['panel_number'], current_contract_role=roles[row['instance_id']],
                        legacy_development_exposed=row['instance_id'] in legacy['excluded_development_ids'])
            reader.check(index[row['task_number'] - 1] == row['instance_id'] and
                         row['partition'] == item['current_contract_role'], 'Canonical task identity/role differs')
            if row['status'] != 'pending':
                item['independent_actual_HTTP_totals'], http = actual_http(row, pins)
                item['accepted_summary_provenance'] = summary_provenance(row, http, pins)
                item['actual_agent_token_streams'] = [{'HTTP_ordinal': h['ordinal'],
                    'prompt_token_ids_sha256': sha_bytes(json.dumps(h['response']['prompt_token_ids']).encode()),
                    'completion_token_ids_sha256': sha_bytes(json.dumps(h['response']['choices'][0]['token_ids']).encode()),
                    'prompt_tokens': h['prompt_tokens'], 'completion_tokens': h['completion_tokens']}
                    for h in http if h['role'] == 'agent']
            records.append(item)
    admitted = [p for p in panels if p['panel_manifest_present']]
    reader.check(all(p['original_actor_owner'] == admitted[0]['original_actor_owner'] and
                     p['server_config_sha256'] == admitted[0]['server_config_sha256'] for p in admitted),
                 'Original shared actor/config changed')
    totals, triplets = {}, []
    for arm in ARMS:
        group = [r for r in records if r['arm'] == arm and r['status'] != 'pending']
        totals[arm] = {'planned_cells': 6, 'terminal_cells': len(group),
            'resolved': sum(r['qualified_resolved'] is True for r in group),
            'failures_including_unresolved': sum(r['failed_cell_counted'] for r in group),
            'episode_seconds': sum(r['episode_elapsed_seconds'] or 0 for r in group),
            'accepted_compactions': sum(r['accepted_compactions'] or 0 for r in group),
            'HTTP_roles': {role: {key: (max((r['independent_actual_HTTP_totals'][role][key] for r in group),
                                        default=0) if key.startswith('maximum_') else
                                      sum(r['independent_actual_HTTP_totals'][role][key] for r in group))
                                 for key in ('calls', 'successful_HTTP_responses', 'prompt_tokens', 'completion_tokens',
                                             'maximum_actual_combined_tokens', 'maximum_prompt_plus_reserved_output')}
                           for role in ('agent', 'frozen_compactor')}}
    for number in (3, 4, 8, 19, 30, 2):
        group = [r for r in records if r['task_number'] == number]
        snapshots = [r['source_snapshot'] for r in group if r['source_snapshot']]
        reader.check(not snapshots or all(s == snapshots[0] for s in snapshots), 'Per-task reset identities differ')
        streams = {r['arm']: r.get('actual_agent_token_streams', []) for r in group}
        comparisons = []
        for left, right in ((ARMS[0], ARMS[1]), (ARMS[1], ARMS[2]), (ARMS[0], ARMS[2])):
            equal, difference = 0, None
            for call, (a, b) in enumerate(zip(streams[left], streams[right])):
                prompt_equal = a['prompt_token_ids_sha256'] == b['prompt_token_ids_sha256']
                output_equal = a['completion_token_ids_sha256'] == b['completion_token_ids_sha256']
                if not prompt_equal or not output_equal:
                    difference = {'agent_call_index': call, 'prompt_ids_equal': prompt_equal,
                        'completion_ids_equal': output_equal, 'prompt_tokens': [a['prompt_tokens'], b['prompt_tokens']],
                        'completion_tokens': [a['completion_tokens'], b['completion_tokens']]}
                    break
                equal += 1
            comparisons.append({'left': left, 'right': right,
                'available_agent_calls': [len(streams[left]), len(streams[right])],
                'identical_prompt_output_prefix_calls': equal, 'first_difference': difference})
        triplets.append({'task_number': number, 'instance_id': group[0]['instance_id'],
            'current_contract_role': group[0]['current_contract_role'], 'all3_terminal': all(r['status'] != 'pending' for r in group),
            'matching_source_reset_harness_grader_receipts': len(snapshots) == 3,
            'paired_execution_status': {r['arm']: r['status'] for r in group},
            'paired_actual_token_stream_comparisons': comparisons,
            'paired_resolution': {r['arm']: r['qualified_resolved'] for r in group}})
    return {'kind': 'controlled_resum_4090_completed_panels_independent_CPU_assessment_v1',
        'created_at_utc': datetime.now(timezone.utc).isoformat(), 'CPU_only': True,
        'status': 'sealed_all18_fixed_cells' if final else 'partial_do_not_treat_as_final',
        'planned_cells': 18, 'terminal_cells': terminal, 'pending_cells': 18 - terminal,
        'records': records, 'paired_triplets': triplets, 'per_arm_totals': totals,
        'all_terminal_HTTP_cost_captures_complete': all(r['actual_HTTP_cost']['cost_observation_complete']
            for r in records if r['status'] != 'pending'),
        'per_panel_controller_wall_seconds': {str(p['panel_number']): p['pilot_wall_seconds'] for p in panels},
        'source_sha256': pins, 'original_shared_actor_owner': admitted[0]['original_actor_owner'],
        'server_config_sha256': admitted[0]['server_config_sha256'],
        'original_ten_hour_deadline_met': False, 'original_deadline_utc': '2026-10-03T02:04:35.983840Z',
        'full_262144_request_capacity_proved': False, 'strict_native_density_qualified': False,
        'optimizer_admission': False, 'unseen_test_or_population_gain_proved': False,
        'learning_gain_proved': False, 'whole_semantic_summary_fidelity_qualified': False,
        'comparison_limits': ['One fixed seed per task; six historically exposed tasks, including one validation task.',
            '18 cells are not18 independent tasks. Five tasks are current TRAIN, one current VALIDATION; none is unseen TEST.',
            'Same original three4090 actor and configuration, reset identities and rotated arm order remove major hardware/load/reset confounds.',
            'Arm execution is sequential; host co-load, timing variation and divergent sampled trajectories remain.',
            'Observed pre-mechanism prompt variation: #3 call10 grep stdout/stderr ordering; #4 call24 Python function-address strings. No source normalization was applied.',
            'Seed42 does not couple random draws once prompts diverge. Uncompacted summary arms provide no summary mechanism evidence.',
            'append262k is a research baseline and does not satisfy the competition32k ceiling.',
            'Actual HTTP token counts prove observed requests; allocated KV capacity is not a full262k request qualification.',
            'Controlled summaries use6000-character bounded tool observations, unlike the separate native TRAIN fullAPI projection.',
            'Raw model logprobs at temperature.6/topP.95 are not neutral behavior sampling density.',
            'Episode/controller seconds and token counts are measured; no GPU energy, money or campaign duty-cycle estimate is inferred.',
            'This prespecified nonrandom development sample cannot support a population confidence interval or causal learning gain.'],
        'controlled_task19_manual_fidelity': {
            'scope': 'Both accepted P2 summaries and their exact captured source/next requests; selected factual checks only.',
            'positive_observations': ['Both label edited files Attempted/Unverified and retain syntax/test verification as pending.',
                'Broken multiline method signatures and heredoc expansion diagnostic remain in summaries.',
                'Second summary correctly records git checkout reset and executed modify_console_v2.py with syntax still unverified.',
                'First summary is immediately superseded through a second compactor; only second summary reaches next agent HTTP35.'],
            'limitations': ['First summary calls whole heredoc edit failed although raw source27 has exit0 plus command-not-found; that only establishes a diagnostic.',
                'Source57 still uses inspect.stack after attempted removal of import inspect; this specific consistency risk is omitted.',
                '6000-character tool clipping prevents an all-source-facts retention claim.',
                'Neither summary asserts verified tests or successful completed repair, but absence of these sampled overclaims is not full fidelity qualification.']}}


def markdown(report):
    lines = ['# Controlled4090 fixed comparison assessment', '',
        f"Status: {report['status']}; {report['terminal_cells']}/18 terminal. Original ten-hour deadline missed.", '',
        '| Task | Role | append262k | recent32k | summary32k |', '|---|---|---:|---:|---:|']
    for task in report['paired_triplets']:
        result = lambda arm: (task['paired_execution_status'][arm] if task['paired_execution_status'][arm]
                              in ('pending', 'timeout', 'error') else
                              {True: 'resolved', False: 'unresolved'}[task['paired_resolution'][arm]])
        lines.append(f"| #{task['task_number']} {task['instance_id']} | {task['current_contract_role']} | " +
                     ' | '.join(result(arm) for arm in ARMS) + ' |')
    lines += ['', '| Arm | Resolved / planned | Episode minutes | HTTP prompt tokens including compactor | HTTP output tokens including compactor | Compactions |',
              '|---|---:|---:|---:|---:|---:|']
    for arm, total in report['per_arm_totals'].items():
        roles = total['HTTP_roles']
        lines.append(f"| {arm} | {total['resolved']}/6 | {total['episode_seconds']/60:.2f} | " +
                     f"{sum(r['prompt_tokens'] for r in roles.values()):,} | " +
                     f"{sum(r['completion_tokens'] for r in roles.values()):,} | {total['accepted_compactions']} |")
    lines += ['', '## Interpretation', '',
              'These are descriptive outcomes of six fixed development tasks. No unseen-test, population or learning gain is established. Summary costs include every captured compactor request. Unresolved, timeout and error cells remain in the denominator.', '',
              '## Limits', ''] + ['- ' + s for s in report['comparison_limits']]
    lines += ['', '## #19 controlled summary factual checks', '']
    for category in ('positive_observations', 'limitations'):
        lines += ['- ' + s for s in report['controlled_task19_manual_fidelity'][category]]
    lines += ['', '## Evidence', '',
              f"Machine-readable assessment: [{OUT.name}.json]({OUT}.json). Source SHA256 pins and exact HTTP/source joins are included there.",
              f"Recompute on CPU: `/usr/bin/python3 {Path(__file__)} --final --write-reports` (outputs are create-only).", '']
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--final', action='store_true')
    parser.add_argument('--write-reports', action='store_true')
    args = parser.parse_args()
    reader.check(not args.write_reports or args.final, 'Partial observations cannot seal final reports')
    report = assess(args.final)
    if args.write_reports:
        with OUT.with_suffix('.json').open('x') as stream:
            json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write('\n')
        with OUT.with_suffix('.md').open('x') as stream:
            stream.write(markdown(report))
    print(json.dumps({key: report[key] for key in ('status', 'planned_cells', 'terminal_cells', 'pending_cells',
                                                'per_arm_totals', 'per_panel_controller_wall_seconds')}, sort_keys=True))


if __name__ == '__main__':
    main()
