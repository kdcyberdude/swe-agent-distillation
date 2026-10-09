"""Bounded CPU-only collector/readout integration and hostile coverage proof."""
import argparse
import copy
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import tempfile
import time

import e2b_next_TRAIN_summary_projection_seed1_resume_20261008 as worker
import e2b_next_TRAIN_summary_projection_seed1_readout_resume_20261008 as reader
import e2b_summary_visible_projection_resume_20261008 as projection

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    require = worker.require
    require(not args.output.exists() and len(os.sched_getaffinity(0)) == 1
            and os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'Fresh oneCPU/noCUDA proof required')
    started = time.monotonic()
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Seed1 CPU integration110s')))
    signal.setitimer(signal.ITIMER_REAL, 110)
    checks = []
    def passed(name, condition):
        require(condition, name)
        checks.append(name)
    def rejected(name, operation):
        try:
            operation()
        except (ValueError, RuntimeError):
            checks.append(name)
        else:
            raise ValueError('Negative case passed: ' + name)
    seams = {}
    for module in (worker, reader):
        source, changes = module.module_source()
        compile(source, module.__file__, 'exec')
        recovered = source
        for before, after in reversed(changes):
            recovered = recovered.replace(after, before)
        passed(Path(module.__file__).stem + '_entire_original_source_inverse', recovered == module.ORIGINAL.read_text())
        seams[Path(module.__file__).name] = [{'before': before, 'after': after} for before, after in changes]
    prefix, record = worker.validate_prefix()
    passed('real_earned_prefix0_no_summary_and_unchanged_record', prefix['completed_indices'] == [0])
    namespace = worker.prepared()
    runtime = namespace.prepared()
    passed('actual_parent_collector_entry_is_new_worker', runtime.main.__globals__['__file__'] == str(Path(worker.__file__).resolve()))
    passed('actual_parent_core_calls_only_new_remaining_collector',
           runtime.main.__globals__['learner'].core().full_cycle is worker.remaining_collectors)
    passed('all_actual_learner_reload_entrypoints_forbidden', all(
        getattr(runtime.Parent, name).__name__ == 'forbidden'
        for name in ('learn', 'learner_phase', '_learner_phase', 'reload_actor', '_reload_actor')))
    identity = copy.deepcopy(prefix['actor_identity'])
    identity['actor_worker_pid'] += 1  # Synthetic identity-only callback test, no live owner assertion.
    callback_indices = []
    original_geometry = worker.geometry
    try:
        worker.geometry = lambda row, index, current, cycle: {'attempt_index': index, 'fixture': True}
        def collect(index, current, cycle):
            callback_indices.append(index)
            return {'reward': 0., 'segments': [], 'request_token_counts': []}
        def forbidden(*args, **kwargs):
            raise RuntimeError('No learner/export/reload callback is admitted')
        result = worker.remaining_collectors(collect_attempt=collect, identity=identity, cycle_id=record['cycle_id'],
            learn_export=forbidden, actor_reload=forbidden, fresh_learner_reload=forbidden)
        passed('only_original_pending_seed1_dispatched_no_other_index', callback_indices == [1]
               and result['new_tool_attempts'] == 1 and result['completed_indices_this_epoch'] == [1])
        passed('no_K6_variance_update_or_original_protocol_promotion', result['full_K6_or_variance_or_update_qualified'] is False
               and result['learner_or_export_or_reload_or_restore_called'] is False
               and result['original_raw_source_failure_requalified'] is False)
        rejected('old_actor_epoch_cannot_be_impersonated', lambda: worker.remaining_collectors(
            collect_attempt=collect, identity=prefix['actor_identity'], cycle_id=record['cycle_id'],
            learn_export=forbidden, actor_reload=forbidden, fresh_learner_reload=forbidden))
        rejected('different_initial_policy_rejected', lambda: worker.remaining_collectors(
            collect_attempt=collect, identity={**identity, 'policy_checkpoint': 'changed'}, cycle_id=record['cycle_id'],
            learn_export=forbidden, actor_reload=forbidden, fresh_learner_reload=forbidden))
    finally:
        worker.geometry = original_geometry
    audit = json.loads(worker.AUDIT.read_text())
    packet = json.loads(Path(audit['replay_packet']['path']).read_text())
    raw_path = Path(next(path for path in audit['source_sha256'] if path.endswith('/attempt1/trajectory.json')))
    raw = json.loads(raw_path.read_text())['messages']
    witness = copy.deepcopy(audit['projection'])
    request = packet['candidate_original_context_algorithm_request']
    with tempfile.TemporaryDirectory(prefix='e2b-seed1-coverage-CPU-') as temporary:
        directory = Path(temporary)
        attempt = directory / 'attempt1'
        attempt.mkdir()
        def fixture_write(name, value, lines=False):
            (attempt / name).write_text(('\n'.join(json.dumps(row) for row in value)+'\n') if lines else json.dumps(value))
        fixture_write('e2b-episode.json', {'attempt_index': 1})  # Parser fixture, no real episode qualification.
        fixture_write('trajectory.json', {'messages': raw})
        fixture_write('context_stats.json', {'summary_count': 1, 'summary_seconds': 0., 'summary_input_tokens': request['input_tokens'],
                      'summary_output_tokens': 12, 'context_errors': []})
        fixture_write('summary-projection-witness.jsonl', [witness], True)
        visible = projection.payload([{key: value for key, value in entry.items() if key != 'extra'}
                                      for entry in raw[witness['source_begin']:witness['source_end']]], witness['source_begin'])
        context = {**request, 'kind': 'summary_chunk', 'request_kind': 'summary_chunk', 'source_begin': witness['source_begin'],
                   'source_end': witness['source_end'], 'source_sha256': witness['projected_source_sha256'],
                   'chunk_index': 0, 'chunk_start': 0, 'chunk_end': len(visible), 'chunk_text': visible,
                   'chunk_sha256': projection.hashlib.sha256(visible.encode()).hexdigest()}
        compact = {'event': 'compaction', 'source_begin': witness['source_begin'], 'source_end': witness['source_end'],
                   'source_sha256': witness['projected_source_sha256'], 'source_chars': len(visible), 'chunks': 1}
        fixture_write('context_requests.jsonl', [context], True)
        fixture_write('context_events.jsonl', [compact], True)
        coverage = reader.summary_coverage(directory)
        passed('actual_retained_raw_and_projected_fixture_coverage_pass', len(coverage) == 1
               and coverage[0]['actual_projection_branch_exercised'] is True)
        wrong = copy.deepcopy(witness)
        wrong['messages'][2]['projected_message_sha256'] = 'changed'
        fixture_write('summary-projection-witness.jsonl', [wrong], True)
        rejected('changed_model_visible_field_hash_rejected', lambda: reader.summary_coverage(directory))
        fixture_write('summary-projection-witness.jsonl', [witness], True)
        wrong_context = copy.deepcopy(context)
        wrong_context['chunk_end'] -= 1
        fixture_write('context_requests.jsonl', [wrong_context], True)
        rejected('lost_final_source_character_rejected', lambda: reader.summary_coverage(directory))
        fixture_write('context_requests.jsonl', [context, context], True)
        rejected('duplicated_summary_source_chunk_rejected', lambda: reader.summary_coverage(directory))
        fixture_write('context_requests.jsonl', [{**context, 'max_tokens': 1024}], True)
        rejected('increased_summary_budget_rejected', lambda: reader.summary_coverage(directory))
        fixture_write('context_requests.jsonl', [context], True)
        fixture_write('context_stats.json', {'summary_count': 0, 'summary_seconds': 0., 'summary_input_tokens': 0,
                      'summary_output_tokens': 0, 'context_errors': ['fixture_failed_summary']})
        rejected('partial_summary_cannot_be_a_terminal_candidate_episode', lambda: reader.summary_coverage(directory))
    for module in (worker, reader):
        output = subprocess.run([sys.executable, module.__file__], capture_output=True, text=True, timeout=20, check=True)
        report = json.loads(output.stdout)
        passed(Path(module.__file__).stem + '_default_off_no_GPU_HTTP',
               report.get('GPU_HTTP_framework_calls', report.get('GPU_HTTP_Docker_framework_calls')) == 0)
    passed('no_framework_import_or_GPU_HTTP_Docker_service_calls', 'torch' not in sys.modules)
    report = {'schema': 'e2b_summary_projection_seed1_collector_reader_CPU_proof_v1', 'status': 'PASS',
              'checks_passed': len(checks), 'checks': checks, 'source_seams': seams,
              'retained_projection_audit': {'path': str(worker.AUDIT), 'sha256': worker.sha(worker.AUDIT)},
              'earned_prefix': {'path': str(worker.PREFIX), 'sha256': worker.PREFIX_SHA},
              'source_sha256': {str(path): worker.sha(path) for path in
                 (Path(__file__), Path(worker.__file__), Path(reader.__file__), Path(projection.__file__), worker.ORIGINAL, reader.ORIGINAL)},
              'synthetic_fixtures_are_not_model_responses_or_episode_rewards': True,
              'real_episode_or_performance_or_quality_qualified': False, 'GPU_HTTP_Docker_service_calls': 0,
              'CPU': {'wall_seconds': time.monotonic()-started, 'affinity': sorted(os.sched_getaffinity(0)),
                      'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024}}
    require(report['CPU']['wall_seconds'] <= 110 and report['CPU']['peak_RSS_bytes'] <= 2*2**30, 'CPU resource cap exceeded')
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'status': 'PASS', 'checks_passed': len(checks), 'CPU': report['CPU']}))
    signal.setitimer(signal.ITIMER_REAL, 0)


if __name__ == '__main__':
    main()
