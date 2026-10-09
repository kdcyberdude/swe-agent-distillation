"""Cheap retained terminal/timing screen; never admits a failed training phase."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time
from datetime import datetime, timezone

ROOT = Path('/home/kd/Desktop/proj/gemma_swe')
HERE = ROOT / 'benchmarks/training_perf/research'
LABEL = 'grpo31_TRAIN7_fastapi13786_epoch2_action_journal_resume_20261009_v5'
JOB = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs' / LABEL
PREFIX = 'grpo31-TRAIN7-epoch2-action-journal-retry-resume-20261009'
ACTOR = ROOT / 'grpo_workstation_lab/experiments/RESUMHEADPP1TRAIN7JOURNALE2OCT09D'
EPISODE = ROOT / 'grpo_workstation_lab/experiments/GRPO31TRAIN7JOURNALE2OCT09DATTEMPT2'
EVIDENCE = {}
TOTAL_BYTES = 0


def small(path, parse=True):
    global TOTAL_BYTES
    path = Path(path)
    assert path.is_file() and not path.is_symlink() and path.stat().st_size <= 2**20, str(path)
    raw = path.read_bytes()
    TOTAL_BYTES += len(raw)
    assert TOTAL_BYTES <= 8 * 2**20, 'Aggregate small-input budget exceeded'
    EVIDENCE[str(path)] = {'sha256': hashlib.sha256(raw).hexdigest(), 'bytes': len(raw)}
    return json.loads(raw) if parse else raw


def digest(path):
    path = str(path)
    if path not in EVIDENCE:
        small(path, False)
    return EVIDENCE[path]['sha256']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    assert args.run, 'Default off; explicit CPU metadata readout only'
    assert os.sched_getaffinity(0) == {21}, 'Only assigned CPU21'
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'Empty CUDA visibility required'
    assert all(os.environ.get(k) == '1' for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'))
    assert resource.getrlimit(resource.RLIMIT_AS)[0] <= 2**30, 'At most 1 GiB address space'
    assert not args.output.exists(), 'Append-only result'
    signal.alarm(90)
    started = time.monotonic()
    receipt = small(JOB / 'receipt.json')
    launch = small(JOB / 'launch.json')
    job = small(JOB / 'job.json')
    mf = HERE / (PREFIX + '-manifest-admitted-v5.json')
    plan_path = HERE / (PREFIX + '-admitted-plan-v5.json')
    plan = small(plan_path)
    assert small(mf) == job and digest(JOB / 'job.json') == launch['job_sha256']
    assert launch['source_sha256'] == job['source_sha256']
    assert job['source_sha256'][str(plan_path)] == digest(plan_path)
    phase = small(JOB / 'worker/result.json')
    assert phase['episode_directory'] == str(EPISODE)
    result = small(EPISODE / 'bounded-episode-result.json')
    failure = result['result']
    assert receipt['exit_code'] == 1 and receipt['timed_out'] is False
    assert phase['completed'] is False and failure['status'] == 'timeout'
    assert failure['seed'] == 2026092902 and failure['rollout_index'] == 2
    assert phase['original_episode_seconds'] == 1800 and phase['attempt_results'] == []
    assert all(phase[k] is False for k in ('optimizer_admission', 'K6_admission', 'full_cycle_admission', 'quality_admission', 'performance_qualified'))
    lifetime = small(EPISODE / 'attempt-lifetime-admission.json')
    properties = small(EPISODE / 'actual-episode-properties.json')
    owned = small(EPISODE / 'actual-terminal-owned.json')
    attempt = Path(failure['output_directory'])
    cleanup = small(attempt / 'parent_owned_Docker_cleanup_v1.json')
    assert cleanup['reconciled'] is True and cleanup['owned_after'] == []
    assert small(attempt / 'collection_attempt_result_v1.json') == failure
    # Run only the original cheap phase gate, before any large archive/journal reader.
    sys.path.insert(0, str(HERE))
    import grpo31_TRAIN7_action_journal_readout_resume_20261009_v5 as reader
    namespace = reader.prepared(2)
    gate = namespace['complete_result_gate']
    gate_origin = gate.__code__.co_filename.split(':', 1)[0]
    gate_source = {'path': gate_origin, 'sha256': digest(gate_origin)}
    try:
        gate(phase)
    except ValueError as error:
        gate_result = {'admitted': False, 'error_type': type(error).__name__, 'error': str(error)}
    else:
        raise AssertionError('Failed original phase unexpectedly admitted')
    reader_source = {'path': reader.__file__, 'sha256': digest(reader.__file__)}
    assert 'torch' not in sys.modules, 'No tensor/model inspection in this CPU screen'
    manifest = small(ACTOR / 'manifest.json')
    runtime_path = ACTOR / 'train7-action-journal-runtime-admission-v5.json'
    runtime = small(runtime_path)
    capacity = small(ACTOR / 'capacity/result.json')
    assert capacity['owner']['invocation_id'] == phase['service_owners']['acting']['invocation_id']
    assert manifest['train7_action_journal_admission'] == {'path': str(runtime_path), 'sha256': digest(runtime_path)}
    terminals = {}
    for path in sorted((ACTOR / 'capture').glob('terminal-*.json')):
        terminal = small(path)
        native = terminal['native_request_id']
        assert native not in terminals
        terminals[native] = (path, terminal)
    folders = sorted((ACTOR / 'action-journals').iterdir())
    assert len(folders) <= 128 and len(terminals) <= 128
    rows, issues, roles, native_seen = [], [], {}, set()
    codec = reader.journal.writer.codec
    digest(codec.__file__)
    source_vector = hashlib.sha256(codec.canonical(manifest['source_sha256'])).hexdigest()
    for folder in folders:
        assert folder.is_dir() and not folder.is_symlink()
        installed = small(folder / 'install.json')
        b = installed['binding']
        native, role = b['native_request_id'], b['original_request_role']
        assert native not in native_seen
        native_seen.add(native)
        assert folder.name == 'request-' + str(b['pid']) + '-' + hashlib.sha256(native.encode()).hexdigest()
        assert b['invocation_id'] == phase['service_owners']['acting']['invocation_id']
        assert b['service_manifest_sha256'] == digest(ACTOR / 'manifest.json')
        assert b['runtime_admission_sha256'] == digest(runtime_path) and b['source_vector_sha256'] == source_vector
        assert b['registered_prompt_sha256'] == b['prompt_sha256'] and b['registered_prompt_token_count'] == b['prompt_token_count']
        assert b['policy_version'] == 'base'
        row = {'native_request_id': native, 'role': role, 'folder': str(folder), 'pid': b['pid'], 'requested_tokens': b['requested_max_output_tokens'], 'prompt_tokens': b['prompt_token_count']}
        complete_path = folder / 'completed.json'
        if not complete_path.exists():
            issues.append({'native_request_id': native, 'issue': 'Missing post-fsync completion marker'})
            rows.append(row)
            continue
        complete = small(complete_path)
        assert complete['binding'] == b and complete['native_request_id'] == native
        assert complete['pending_actions'] == 0 and complete['complete_frame_alone_proves_fsync_return'] is False
        assert complete['native_terminal_side_receipts_unchanged'] is True
        count = complete['successful_action_fsync_ack_count']
        assert 0 < count <= b['requested_max_output_tokens']
        timing = complete['timing_ns']
        assert all(type(v) is int and v >= 0 for v in timing.values())
        row.update(reported_fsync_acks=count, timing_ns=timing, journal_bytes_stat_only=(folder / 'actions.journal').stat().st_size)
        if native not in terminals:
            issues.append({'native_request_id': native, 'issue': 'Missing native terminal'})
        else:
            terminal_path, terminal = terminals[native]
            row.update(terminal_path=str(terminal_path), native_terminal_tokens=len(terminal['generated_token_ids']), finish_reason=terminal['finish_reason'])
            assert count == row['native_terminal_tokens'], 'Reported count/terminal metadata mismatch'
        total = roles.setdefault(role, {'requests': 0, 'reported_fsync_acks': 0, 'timing_ns': {k: 0 for k in timing}})
        total['requests'] += 1
        total['reported_fsync_acks'] += count
        for key, value in timing.items():
            total['timing_ns'][key] += value
        rows.append(row)
    for native in sorted(set(terminals) - native_seen):
        issues.append({'native_request_id': native, 'issue': 'Native terminal without journal folder', 'path': str(terminals[native][0])})
    report = {
        'schema': 'grpo31_v5_retained_terminal_metadata_screen_v1',
        'refreshed_utc': datetime.now(timezone.utc).isoformat(), 'job': LABEL,
        'status': 'FAILED_ORIGINAL_EPISODE_DEADLINE_NO_QUALIFIED_CYCLE',
        'first_concrete_failure': failure, 'finished_utc': receipt['finished_utc'],
        'queue_wall_seconds': receipt['wall_seconds'], 'worker_wall_seconds': phase['wall_seconds'],
        'original_episode_seconds': phase['original_episode_seconds'], 'attempt_lifetime': lifetime,
        'episode_properties': properties, 'terminal_owned': owned, 'closures': phase['closures'],
        'original_completion_gate': dict(gate_result, source=gate_source, reader=reader_source),
        'strict_full_reader_dispatch_ready': False,
        'strict_full_reader_blocker': 'Original phase completion gate rejects timeout; no nonempty contiguous completed/graded attempt prefix.',
        'capacity_receipt_observation': {k: capacity[k] for k in ('status', 'input_tokens', 'output_tokens', 'combined_tokens', 'elapsed_seconds', 'policy_density_qualified')},
        'journal_metadata': {'folders': len(folders), 'native_terminals': len(terminals), 'roles': roles, 'requests': rows, 'issues': issues},
        'qualification': {'numerical': None, 'pilot_training_quality': False, 'broader_quality': None, 'genuine_learner_updates': 0, 'graded_reward': None, 'complete_cycle': False, 'performance': False},
        'scope': 'Source/PID/invocation-linked small metadata and reported timing only. No journal payload/checksum, native CURRENT triplet, raw trajectory, numeric memory, model, or broad source-pin audit was read.',
        'timing_scope': 'Serial writer counters within completed native requests; their sum is an observation, not a measured critical path, speedup, or hardware limit.',
        'next_decision': 'Audit the retained incomplete request and journal persistence cost before preparing a corrective original-contract episode. Preserve deadline, reward, CURRENT, per-action durability, native math and SUMMARY semantics.',
        'evidence': EVIDENCE,
        'resources': {'CPU_affinity': sorted(os.sched_getaffinity(0)), 'CUDA_VISIBLE_DEVICES': os.environ['CUDA_VISIBLE_DEVICES'], 'address_space_limit_bytes': resource.getrlimit(resource.RLIMIT_AS)[0], 'small_metadata_bytes_read': TOTAL_BYTES, 'wall_seconds': time.monotonic() - started, 'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024, 'journal_payload_bytes_read': 0, 'GPU_jobs_dispatched': 0},
    }
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
    print(json.dumps({k: report[k] for k in ('status', 'original_completion_gate', 'journal_metadata', 'resources')})[:12000])


if __name__ == '__main__':
    main()
