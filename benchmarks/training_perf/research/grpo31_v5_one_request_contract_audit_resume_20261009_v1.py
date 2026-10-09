"""Default-off retained request forensic audit; no service, training or promotion."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import time
from datetime import datetime, timezone

import grpo31_TRAIN7_action_journal_CPU_audit_resume_20261009_v5 as original

HERE = Path(__file__).resolve().parent
HELD = HERE / 'grpo31-v5-one-request-contract-audit-resume-20261009-preparation-v1.json'


def run(plan):
    read, require, writer = original.read_small, original.require, original.writer
    held = read(HELD)
    require(plan['root_authorized_once'] is True and plan['held_preparation'] == {'path': str(HELD), 'sha256': original.sha(HELD)}, 'Fresh root admission required')
    require(plan['source_sha256'] == held['source_sha256'], 'Exact held source contract')
    for path, expected in plan['source_sha256'].items():
        require(Path(path).stat().st_size <= 2**20 and original.sha(path) == expected, 'Fresh bounded source pin: ' + path)
    screen = read(held['terminal_screen']['path'])
    require(original.sha(held['terminal_screen']['path']) == held['terminal_screen']['sha256'], 'Exact retained terminal screen')
    require(screen['original_completion_gate']['admitted'] is False and screen['qualification']['complete_cycle'] is False, 'Failed phase remains ineligible')
    row = held['selected_request']
    artifact, folder = Path(held['artifact_root']), Path(row['folder'])
    require(folder.is_dir() and not folder.is_symlink() and set(p.name for p in folder.iterdir()) == {'install.json', 'actions.journal', 'completed.json'}, 'One exact closed request only')
    installed, complete = read(folder / 'install.json'), read(folder / 'completed.json')
    b = installed['binding']
    require(b == complete['binding'] and b['native_request_id'] == row['native_request_id'], 'Exact same independent native request')
    manifest, runtime = read(artifact / 'manifest.json'), read(artifact / 'train7-action-journal-runtime-admission-v5.json')
    resident_path = artifact / 'resident' / ('resident-pp0-' + str(b['pid']) + '.json')
    resident = read(resident_path)
    require(b['pid'] == resident['pid'] and b['invocation_id'] == resident['invocation_id'] and b['activation_nonce'] == resident['boot_id'] and resident['pp_rank'] == 0, 'Original resident PID/invocation/activation')
    require(b['resident_receipt_sha256'] == original.sha(resident_path)
        and b['runtime_admission_sha256'] == original.sha(artifact / 'train7-action-journal-runtime-admission-v5.json')
        and b['service_manifest_sha256'] == original.sha(artifact / 'manifest.json')
        and b['source_vector_sha256'] == hashlib.sha256(writer.codec.canonical(manifest['source_sha256'])).hexdigest()
        and b['writer_source_sha256'] == original.sha(writer.__file__)
        and b['installer_source_sha256'] == runtime['installer']['sha256']
        and b['framing_source_sha256'] == original.sha(writer.codec.__file__)
        and b['matched_fixed_call_qualification'] == runtime['matched_fixed_call_qualification'], 'Exact runtime/source/ownership authority')
    require(b['policy_version'] == 'base' and b['original_request_role'] == 'original_ACTING_episode'
        and b['original_request_seed'] == 2026092902 and b['capacity_ignore_eos'] is False
        and b['requested_max_output_tokens'] == 2048
        and b['registered_prompt_sha256'] == b['prompt_sha256']
        and b['registered_prompt_token_count'] == b['prompt_token_count'], 'Protected original BASE seed/prompt/output contract')
    journal = folder / 'actions.journal'
    require(journal.is_file() and not journal.is_symlink() and journal.stat().st_size <= 16 * 2**20, 'At most 16 MiB retained journal')
    require(complete['journal_sha256'] == original.sha(journal) and complete['pending_actions'] == 0
        and complete['complete_frame_alone_proves_fsync_return'] is False
        and complete['native_terminal_side_receipts_unchanged'] is True, 'Independent executed acknowledgment marker')
    terminal_path = Path(row['terminal_path'])
    terminal = read(terminal_path)
    require(terminal['native_request_id'] == b['native_request_id'], 'Original native terminal join')
    tokens, count, tip, capture_bytes = terminal['generated_token_ids'], 0, writer.codec.ZERO, 0
    for kind, action in original.stream.iter_journal(journal, b, 16 * 2**20, 2048):
        require(kind == 'action' and action['sequence'] == count and count < len(tokens), 'Exact contiguous recovery; retain first malformed frame')
        records = []
        for row in action['records']:
            path = artifact / 'capture' / row['name']
            require(path.is_file() and not path.is_symlink() and path.stat().st_size == len(row['payload'])
                and path.read_bytes() == row['payload'], 'Original materialized action bytes')
            capture_bytes += len(row['payload'])
            require(capture_bytes <= 16 * 2**20, 'At most 16 MiB materialized payload')
            records.append(json.loads(row['payload']))
        raw, ordinary, committed = records
        require(raw['native_request_id'] == ordinary['native_request_id'] == committed['native_request_id'] == b['native_request_id']
            and raw['pid'] == ordinary['pid'] == committed['pid'] == b['pid']
            and raw['position'] == ordinary['position'] == committed['position'] == count
            and raw['prompt_sha256'] == ordinary['prompt_sha256'] == committed['prompt_sha256'] == b['prompt_sha256']
            and raw['prompt_token_count'] == ordinary['prompt_token_count'] == committed['prompt_token_count'] == b['prompt_token_count']
            and raw['invocation_id'] == committed['invocation_id'] == b['invocation_id']
            and raw['actor_manifest_sha256'] == committed['actor_manifest_sha256'] == b['service_manifest_sha256']
            and raw['selected_token_id'] == ordinary['sampled_token_id'] == committed['selected_token_id'] == tokens[count]
            and raw['current_native_logprob'] == committed['current_native_logprob']
            and committed['raw_current_receipt'] == action['records'][0]['name']
            and committed['raw_current_receipt_sha256'] == hashlib.sha256(action['records'][0]['payload']).hexdigest(), 'Original graph/action IDs, native CURRENT, raw digest and terminal token coverage')
        count += 1
        tip = action['frame_sha256']
    require(count == len(tokens) == complete['successful_action_fsync_ack_count'] and tip == complete['last_acknowledged_frame_sha256'], 'Complete independent executed count/tip/recovery')
    tree = ast.parse(Path(writer.__file__).read_text())
    cls = next(x for x in tree.body if isinstance(x, ast.ClassDef) and x.name == 'RequestJournals')
    write = next(x for x in cls.body if isinstance(x, ast.FunctionDef) and x.name == 'write')
    text = ast.unparse(write)
    require(text.count("os.fsync(ctx['fd'])") == 1
        and text.index("write_all(ctx['fd'], packet)") < text.index("os.fsync(ctx['fd'])") < text.index("ctx['acked'] += 1") < text.index("ctx['pending'] = []"), 'Original one fsync/action precedes every acknowledgment and pending clear')
    return {'status': 'ONE_RETAINED_REQUEST_SOURCE_FSYNC_TRIPLET_TERMINAL_RECOVERY_JOINED',
        'native_request_id': b['native_request_id'], 'actions': count, 'journal_bytes': journal.stat().st_size,
        'materialized_capture_bytes': capture_bytes, 'original_reported_timing_ns': complete['timing_ns'],
        'call_path': {'one_persistent_journal_descriptor_per_native_request': True,
            'journal_append_fsync_once_per_action_before_acknowledgment': True,
            'materialized_triplet_files_closed_before_journal_commit': True,
            'initial_file_and_directory_and_install_durability_are_request_setup': True,
            'final_hash_and_durable_completion_and_directory_sync_are_request_finish': True,
            'native_request_reuse_and_existing_record_overwrite_forbidden': True},
        'scope': 'One retained request forensic integrity/recovery check, with original decoder. No whole-inventory, higher-precision numerical, policy-gradient, q, learner, reward or complete-cycle qualification.',
        'required_durability_batching_or_relaxation_admitted': False,
        'next_decision': 'No redundant per-action fsync is established. Preserve acknowledgment after successful fsync. A separately prespecified same-filesystem retained-frame replay can screen storage allocation cost without changing graph/action IDs, recovery, file bytes, native math, SUMMARY, q or protected learner gates.',
        'qualification': {'complete_cycle': False, 'performance': False, 'genuine_learner_updates': 0, 'numerical': None, 'pilot_training_quality': False}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    original.require(args.run and not args.output.exists(), 'Default off, append-only output')
    original.require(os.sched_getaffinity(0) == {21} and os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'Only assigned CPU21, no GPU')
    original.require(resource.getrlimit(resource.RLIMIT_AS)[0] <= 2**30, 'At most 1 GiB address space')
    original.require(all(os.environ.get(k) == '1' for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')), 'One math thread')
    signal.alarm(85)
    started = time.monotonic()
    result = {'schema': 'grpo31_one_retained_request_contract_audit_v1', 'created_utc': datetime.now(timezone.utc).isoformat()}
    try:
        result.update(run(original.read_small(args.plan)))
    except Exception as error:
        result.update(status='RETAINED_FIRST_CONTRACT_FAILURE', error={'type': type(error).__name__, 'message': str(error)}, complete_cycle=False, performance=False)
    result['resources'] = {'CPU_affinity': sorted(os.sched_getaffinity(0)), 'CUDA_VISIBLE_DEVICES': os.environ['CUDA_VISIBLE_DEVICES'], 'address_space_limit_bytes': resource.getrlimit(resource.RLIMIT_AS)[0], 'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024, 'wall_seconds': time.monotonic() - started, 'GPU_jobs_dispatched': 0}
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print(json.dumps(result))
    raise SystemExit(0 if result['status'].startswith('ONE_RETAINED_REQUEST') else 1)


if __name__ == '__main__':
    main()
