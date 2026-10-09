"""Held independent readout: actual seed1 q, episode, cleanup and summary coverage."""
import ast
import json
from pathlib import Path
import types

import e2b_next_TRAIN_summary_projection_seed1_resume_20261008 as worker
import e2b_summary_visible_projection_resume_20261008 as projection

HERE = Path(__file__).resolve().parent
ORIGINAL = HERE / 'e2b_next_TRAIN_collector_readout_v2_resume_20261008.py'
ORIGINAL_SHA = 'a85e5c02279acc9268edfbae8d42ebad0cc0a4ee0a7b48032422399c6e9a4466'


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def summary_coverage(directory):
    reports = []
    for path in sorted(directory.glob('attempt*/e2b-episode.json')):
        attempt = path.parent
        raw = json.loads((attempt / 'trajectory.json').read_text())['messages']
        stats = json.loads((attempt / 'context_stats.json').read_text())
        contexts = rows(attempt / 'context_requests.jsonl')
        events = rows(attempt / 'context_events.jsonl') if (attempt / 'context_events.jsonl').exists() else []
        witnesses = rows(attempt / 'summary-projection-witness.jsonl') if (attempt / 'summary-projection-witness.jsonl').exists() else []
        completed = [row for row in events if row.get('event') == 'compaction']
        worker.require(len(witnesses) == len(completed) == stats['summary_count']
                       and stats['context_errors'] == [], 'A terminal episode requires each candidate summary committed')
        for witness, compact in zip(witnesses, completed):
            begin, end = witness['source_begin'], witness['source_end']
            entries = raw[begin:end]
            expected = [{key: value for key, value in entry.items() if key != 'extra'} for entry in entries]
            raw_payload, visible_payload = projection.payload(entries, begin), projection.payload(expected, begin)
            worker.require(witness['schema'] == projection.CONTRACT and witness['removed_field'] == 'extra'
                and witness['all_original_prepared_fields_conserved'] is True
                and witness['raw_records_rewritten'] is False and witness['original_all_raw_character_contract_passed'] is False
                and witness['raw_source_sha256'] == projection.hashlib.sha256(raw_payload.encode()).hexdigest()
                and witness['projected_source_sha256'] == compact['source_sha256'] == projection.hashlib.sha256(visible_payload.encode()).hexdigest()
                and witness['raw_source_characters'] == len(raw_payload) and witness['raw_source_bytes'] == len(raw_payload.encode())
                and witness['projected_source_characters'] == compact['source_chars'] == len(visible_payload)
                and witness['projected_source_bytes'] == len(visible_payload.encode()), 'Actual raw/visible source coverage hashes differ')
            expected_messages = [{'source_message_index': begin + index,
                'raw_message_sha256': projection.digest(entry), 'projected_message_sha256': projection.digest(visible),
                'conserved_field_names': list(visible),
                'removed_extra_sha256': projection.digest(entry['extra']) if 'extra' in entry else None}
                for index, (entry, visible) in enumerate(zip(entries, expected))]
            worker.require(witness['messages'] == expected_messages, 'Original model-visible message fields changed')
            chunks = [row for row in contexts if row['kind'] == 'summary_chunk'
                      and row['request_kind'] == 'summary_chunk' and row['source_begin'] == begin and row['source_end'] == end]
            offset = 0
            for index, chunk in enumerate(chunks):
                worker.require(chunk['chunk_index'] == index and chunk['chunk_start'] == offset
                    and chunk['chunk_text'] == visible_payload[offset:chunk['chunk_end']]
                    and chunk['chunk_sha256'] == projection.hashlib.sha256(chunk['chunk_text'].encode()).hexdigest()
                    and chunk['source_sha256'] == witness['projected_source_sha256']
                    and chunk['max_tokens'] == 512 and chunk['input_tokens'] == len(chunk['input_token_ids'])
                    and chunk['input_tokens'] + 512 <= 32768, 'Actual accepted summary chunks lost coverage or changed budgets')
                offset = chunk['chunk_end']
            worker.require(offset == len(visible_payload) and len(chunks) == compact['chunks'],
                           'Actual complete projected source must appear once in ordered accepted chunks')
        reports.append({'attempt_index': json.loads(path.read_text())['attempt_index'],
            'summary_count': stats['summary_count'], 'summary_seconds': stats['summary_seconds'],
            'summary_input_tokens': stats['summary_input_tokens'], 'summary_output_tokens': stats['summary_output_tokens'],
            'actual_projection_branch_exercised': stats['summary_count'] > 0,
            'whole_projected_source_coverage_verified': True, 'witnesses': witnesses,
            'original_all_raw_character_contract_requalified': False})
    return reports


def verify_candidate_group(group, records, runtime):
    prefix, earned = worker.validate_prefix()
    worker.require(len(records) == 1 and records[0]['attempt_index'] == 1
                   and worker.policy(runtime['identity']) == prefix['common_policy']
                   and runtime['cycle_id'] == earned['cycle_id'], 'Actual seed1/prefix common policy differs')
    row = records[0]
    worker.require(group['schema'] == 'e2b_next_TRAIN_summary_projection_seed1_actual_epoch_v1'
        and group['completed_indices_this_epoch'] == [1] and group['new_tool_attempts'] == 1
        and group['actor_identity'] == runtime['identity'] and group['logical_cycle_id'] == runtime['cycle_id']
        and group['actual_new_record_geometry'] == {key: row[key] for key in
             ('attempt_index', 'seed', 'rollout_id', 'reset_id', 'reward', 'calls', 'actions', 'maximum_full_tokens')}
        and group['actual_new_rewards'] == [row['reward']] and group['actual_new_calls'] == row['calls']
        and group['earned_prefix'] == {'path': str(worker.PREFIX), 'sha256': worker.PREFIX_SHA}
        and group['earned_prefix_recollected_or_rewritten'] is False
        and group['summary_input_protocol'] == projection.CONTRACT
        and group['original_raw_source_failure_requalified'] is False
        and group['full_K6_or_variance_or_update_qualified'] is False
        and group['learner_or_export_or_reload_or_restore_called'] is False,
        'Actual seed1-only collector metadata or protocol differs')


def module_source():
    worker.require(worker.sha(ORIGINAL) == ORIGINAL_SHA, 'Original strict task7 reader changed')
    source = ORIGINAL.read_text()
    tree = ast.parse(source)
    assess = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'assess')
    complete = next(node for node in assess.body if isinstance(node, ast.If)
                    and isinstance(node.test, ast.Name) and node.test.id == 'complete')
    body = ast.get_source_segment(source, complete)
    tail = body.index("        group=parent['cycle'];mean=")
    old_tail = body[tail:body.index('\n    else:variance=None')]
    seams = [
        ('e2b_next_TRAIN_collector_v2_resume_20261008.py', Path(worker.__file__).name),
        ("controller['planned_indices']==list(range(6))", "controller['planned_indices']==[1]"),
        ("parent['planned_new_indices']==list(range(6))", "parent['planned_new_indices']==[1]"),
        ("parent['one_actor_epoch_expected_for_all6'] is True", "parent['one_actor_epoch_expected_for_all6'] is False"),
        ("[r['attempt_index'] for r in rows]==list(range(len(rows))) and len(rows)<=6",
         "[r['attempt_index'] for r in rows]==[1][:len(rows)] and len(rows)<=1"),
        ("controller['status']=='NEW_REAL_K6_COLLECTOR_RETURNED'", "controller['status']=='NEW_REAL_SEED1_COLLECTOR_RETURNED'"),
        ("roles['labels']==['actor0',*[f'collector{i}' for i in range(6)]]", "roles['labels']==['actor0','collector1']"),
        ('and len(rows)==6 and not', 'and len(rows)==1 and not'),
        (old_tail, "        verify_candidate_group(parent['cycle'],rows,runtime);variance=None"),
        ("'status':'SIX_NEW_REAL_TRAIN_ATTEMPTS_ONE_ACTUAL_EPOCH_CLOSED' if complete else 'PARTIAL_NEW_TRAIN_GROUP_FAILURE_RETAINED'",
         "'status':'NEW_PROTOCOL_SEED1_REAL_EPISODE_CLOSED' if complete else 'NEW_PROTOCOL_SEED1_FAILURE_RETAINED'"),
        ("'pending_indices':list(range(len(rows),6))", "'pending_indices':[index for index in range(1,6) if index not in [row['attempt_index'] for row in rows]]"),
        ("'all6_qualified':complete", "'all6_qualified':False,'new_seed1_episode_qualified':complete"),
        ("'original_zero_variance_skip_required':complete and variance==0,'genuine_variance_observed':complete and variance>0",
         "'original_zero_variance_skip_required':False,'genuine_variance_observed':False"),
        ("'protocol':packet['optimization_protocol']", "'protocol':packet['optimization_protocol'],'summary_input_protocol':SUMMARY_INPUT_PROTOCOL,'summary_coverage':summary_coverage(directory),'earned_prefix':{'path':str(PREFIX),'sha256':PREFIX_SHA}"),
    ]
    changed = source
    for before, after in seams:
        worker.require(changed.count(before) == 1, 'Exact independent reader seam changed: ' + before[:90])
        changed = changed.replace(before, after)
    recovered = changed
    for before, after in reversed(seams):
        worker.require(recovered.count(after) == 1, 'Ambiguous reader source inverse')
        recovered = recovered.replace(after, before)
    worker.require(recovered == source, 'Original q/episode/cleanup reader inverse changed')
    return changed, seams


def prepared():
    scope = {'__name__': '_e2b_summary_projection_seed1_independent_reader', '__file__': str(Path(__file__).resolve()),
             'verify_candidate_group': verify_candidate_group, 'summary_coverage': summary_coverage,
             'SUMMARY_INPUT_PROTOCOL': projection.CONTRACT, 'PREFIX': worker.PREFIX, 'PREFIX_SHA': worker.PREFIX_SHA}
    exec(compile(module_source()[0], str(ORIGINAL) + ':explicit-summary-protocol-seed1-readout', 'exec'), scope)
    return types.SimpleNamespace(**scope)


if __name__ == '__main__':
    prepared().main()
