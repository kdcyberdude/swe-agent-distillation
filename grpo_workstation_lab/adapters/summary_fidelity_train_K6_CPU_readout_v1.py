"""Read all six prescribed TRAIN captures; factual summary judgment stays manual."""
import argparse
import hashlib
import json
from pathlib import Path
from types import FunctionType

import summary_fidelity_episode3_CPU_readout_v1 as previous
import summary_fidelity_API_projection_v2 as projection

ROOT, LAB = previous.ROOT, previous.LAB
GROUP = LAB / 'experiments/LONG32KTRAINK6COLLECT1/group'
SEEDS = tuple(range(2026100310, 2026100316))
sha, need = previous.sha, previous.need


def command_facts(source):
    facts = previous.command_facts(source)
    messages = {x['source_message_index']: x['message'] for x in source}
    for fact in facts:
        message = messages[fact['source_message_index']]
        fact['source_content'] = message.get('content') or ''
        fact['source_message_sha256'] = sha(json.dumps(message, ensure_ascii=False).encode())
        fact['exit_zero_proves_success'] = False
        fact['failure_or_contradiction_interpretation'] = 'pending_manual_reading_of_full_content'
    return facts


def inspect_attempt(index, validate_terminal=False):
    run = GROUP / ('attempt_%02d_seed_%d' % (index, SEEDS[index]))
    scope = {**previous.__dict__, 'RUN': run, 'command_facts': command_facts}
    read = FunctionType(previous.snapshot.__code__, scope)
    snapshots = {}

    def snapshot(name):
        if name not in snapshots:
            snapshots[name] = read(name)
        return snapshots[name]

    scope['snapshot'] = snapshot
    record = {'attempt_index': index, 'seed': SEEDS[index], 'run_dir': str(run),
              'terminal_status': 'pending', 'raw_to_API_full_validation': 'pending_terminal_capture',
              'full_semantic_fidelity_qualified': False}
    try:
        observed = FunctionType(previous.inspect.__code__, scope)()
        record.update({k: v for k, v in observed.items() if k not in ('kind', 'reader_source_sha256')})
    except (ValueError, KeyError, TypeError) as error:
        record['capture_structure_observation_error'] = {'type': type(error).__name__, 'message': str(error)}
    events, _ = snapshot('context_events.jsonl')
    requests, _ = snapshot('context_requests.jsonl')
    record['observed_committed_summary_events'] = sum(x.get('event') == 'compaction' for x in events)
    record['accepted_chunk_events'] = [dict(x, source_event_row=i) for i, x in enumerate(events)
                                      if x.get('event') == 'summary_chunk_accepted']
    record['rejected_summary_events'] = [dict(x, source_event_row=i) for i, x in enumerate(events)
                                        if x.get('event') in ('summary_chunk_rejected', 'summary_error')]
    record['source_chunk_records'] = [
        {**{k: v for k, v in x.items() if k not in ('messages', 'input_token_ids')},
         'source_request_row': i, 'input_token_ids_sha256':
         sha(json.dumps(x['input_token_ids'], separators=(',', ':')).encode())}
        for i, x in enumerate(requests) if x.get('kind') == 'summary_chunk']
    record['all_raw_projected_message_mapping_receipts'] = snapshot('summary_projection_receipts_v1.jsonl')[0]
    terminal = run / 'collection_attempt_result_v1.json'
    if terminal.exists():
        value = json.loads(terminal.read_bytes())
        need(value['attempt_index'] == index and value['seed'] == SEEDS[index], 'Terminal attempt binding differs')
        record.update(terminal_status=value['status'], terminal_attempt_result=value,
                      terminal_attempt_result_sha256=sha(terminal.read_bytes()))
    trajectory = run / 'trajectory.json'
    raw = None
    if trajectory.exists():
        data = trajectory.read_bytes()
        record['observed_raw_trajectory_sha256'] = sha(data)
        try:
            raw = json.loads(data)
        except json.JSONDecodeError:
            record['raw_trajectory_JSON_complete'] = False
        else:
            record['raw_trajectory_JSON_complete'] = True
            record['raw_tool_command_facts'] = command_facts([
                {'source_message_index': i, 'message': message}
                for i, message in enumerate(raw['messages'])])
    if validate_terminal and record['terminal_status'] == 'complete':
        need(raw is not None and record['terminal_attempt_result']['Docker_cleanup_verified'] is True,
             'Complete terminal raw capture and owned cleanup required')
        need(json.loads((run / 'result.json').read_bytes())['status'] == 'complete',
             'Actual runner must be complete before final projection validation')
        visible, proof = projection.validate_projection_receipts(run, raw)
        need(sha(trajectory.read_bytes()) == record['observed_raw_trajectory_sha256'],
             'Raw trajectory changed during terminal validation')
        record['raw_to_API_full_validation'] = 'pass_complete_terminal_shared_helper_v2'
        record['terminal_raw_to_API_projection_proof'] = proof
        for commit in record.get('commits', []):
            source = [{'source_message_index': i, 'message': visible[i]}
                      for i in range(commit['source_begin'], commit['source_end'])]
            need(sha(json.dumps(source, ensure_ascii=False).encode()) == commit['source_sha256'],
                 'Committed source differs from terminal projected trajectory')
            commit['raw_to_API_full_validation'] = record['raw_to_API_full_validation']
            commit['terminal_projected_source_messages'] = source
    record['raw_complete_prefix_proofs'] = {name: value[1] for name, value in snapshots.items()}
    return record


def inspect(validate_terminal=False):
    records = [inspect_attempt(i, validate_terminal) for i in range(6)]
    return {'kind': 'summary_fidelity_train_K6_CPU_readout_v1', 'task_number': 19,
            'instance_id': 'rich_4070', 'partition': 'current_lab_TRAIN',
            'legacy_partition': 'development_excluded', 'planned_attempts': 6,
            'terminal_attempts': sum(x['terminal_status'] != 'pending' for x in records),
            'records': records,
            'accepted_chunk_events': sum(len(x['accepted_chunk_events']) for x in records),
            'observed_committed_summary_events': sum(x['observed_committed_summary_events'] for x in records),
            'verified_source_commit_records': sum(len(x.get('commits', [])) for x in records),
            'all_six_outcomes_retained': True, 'optimizer_admission': False,
            'full_semantic_fidelity_qualified': False, 'canonical_matched_policy_qualified': False,
            'quality_or_learning_gain_claim': False, 'GPU_HTTP_Docker_service_lease_actions': False,
            'source_sha256': {str(Path(m.__file__).relative_to(ROOT)): sha(Path(m.__file__).read_bytes())
                              for m in (previous, projection)},
            'reader_source_sha256': sha(Path(__file__).read_bytes()),
            'limitations': ['Accepted chunk events are not committed compactions.',
                            'Prefix observations are not final file hashes or final raw projection admission.',
                            'Exit zero can still contain failed assertions or tracebacks; full outputs require manual reading.',
                            'Source coverage and next-agent HTTP reach do not prove semantic fidelity or learning gain.']}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--validate-terminal', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    report = inspect(args.validate_terminal)
    if args.output:
        need(args.output.resolve().parent == LAB / 'reports' and
             args.output.name.startswith('summary_fidelity_train_K6_') and args.output.suffix == '.json',
             'Create-only owned report path required')
        with args.output.open('x') as stream:
            json.dump(report, stream, indent=2, sort_keys=True)
            stream.write('\n')
    print(json.dumps({k: v for k, v in report.items() if k not in ('records', 'source_sha256', 'limitations')}
                     | ({'output': str(args.output), 'output_sha256': sha(args.output.read_bytes())}
                        if args.output else {})))
