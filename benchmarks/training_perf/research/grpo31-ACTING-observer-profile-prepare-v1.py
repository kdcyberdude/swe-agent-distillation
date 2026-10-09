"""Prepare a fixed first-call observer profile without scanning episode arrays."""
import ast
import hashlib
import json
import os
from pathlib import Path
import resource
import time

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
PREFIX = 'grpo31-ACTING-observer-profile-'
READ_MAX = 8 * 2**20
read_bytes = 0


def read(path, limit=READ_MAX):
    global read_bytes
    with Path(path).open('rb') as stream:
        raw = stream.read(limit + 1)
    read_bytes += len(raw)
    if len(raw) > limit or read_bytes > READ_MAX:
        raise ValueError('Bounded source/metadata read exceeded')
    return raw


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def save(name, row):
    path = HERE / (PREFIX + name)
    with path.open('x') as stream:
        json.dump(row, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write('\n')
    return path, digest(path.read_bytes())


def main():
    global read_bytes
    began = time.monotonic()
    if os.sched_getaffinity(0) != {45}:
        raise ValueError('CPU45 source budget required')
    first_http = ROOT / ('grpo_workstation_lab/experiments/GRPO31TRAIN7FASTAPI13786E2OCT08BATTEMPT2/'
        'group/attempt_02_seed_2026092902/actual_http_calls.jsonl')
    with first_http.open('rb') as stream:
        raw = stream.readline(2**20 + 1)
    read_bytes += len(raw)
    if len(raw) > 2**20 or not raw.endswith(b'\n'):
        raise ValueError('One bounded first ACTING record required')
    row = json.loads(raw)
    body_raw = row['request_body_utf8'].encode()
    response_raw = row['response_body_utf8'].encode()
    body, response = json.loads(body_raw), json.loads(response_raw)
    controls = {'max_tokens': 2048, 'temperature': 1, 'top_p': 1, 'top_k': 0,
        'min_p': 0, 'presence_penalty': 0, 'frequency_penalty': 0,
        'repetition_penalty': 1, 'n': 1, 'seed': 2026092902, 'stream': False}
    if not (row['ordinal'] == 0 and row['request_kind'] == 'agent' and row['http_status'] == 200
        and digest(body_raw) == row['request_body_sha256']
        and digest(response_raw) == row['response_body_sha256']
        and all(body[k] == v for k, v in controls.items())
        and len(response['choices']) == 1 and response['choices'][0]['finish_reason'] == 'tool_calls'
        and response['usage']['prompt_tokens'] == 2626
        and response['usage']['completion_tokens'] == 224):
        raise ValueError('First original seed2 ACTING represented operand changed')
    prompt, tokens = response['prompt_token_ids'], response['choices'][0]['token_ids']
    if len(prompt) != 2626 or len(tokens) != 224:
        raise ValueError('Represented original first-call token rows changed')
    fixture, fixture_sha = save('first-ACTING-original-operand-v1.json', dict(
        schema='grpo31_fixed_first_original_seed2_ACTING_profile_operand_v1',
        original_record_path=str(first_http), original_first_line_sha256=digest(raw),
        request_body_utf8=row['request_body_utf8'], request_body_sha256=digest(body_raw),
        baseline_response_body_utf8=row['response_body_utf8'], baseline_response_body_sha256=digest(response_raw),
        selection='Original first completed ACTING request by source ordinal, before profile outcomes.',
        episode_replay=False, original_timeout_seconds=1800, original_max_steps=60,
        original_seed_roles_and_policy_unchanged=True))
    worker = HERE / 'grpo31_ACTING_observer_profile_resume_20261009.py'
    paths = [worker, Path(__file__), fixture,
        ROOT / 'grpo_workstation_lab/adapters/native_current_head_capture_v1.py',
        ROOT / 'grpo_workstation_lab/adapters/vllm30_v2_capture_tap_v2.py',
        ROOT / 'grpo_workstation_lab/adapters/vllm30_capture_tap_v1.py',
        ROOT / 'grpo_workstation_lab/adapters/vllm30_v2_resident_hook_v5.py',
        ROOT / 'grpo_workstation_lab/adapters/native_current_head_scheduler_finish_v1.py',
        ROOT / 'grpo_workstation_lab/adapters/single5090_native_policy_site_v1/sitecustomize.py',
        HERE / 'grpo31-TRAIN7-independent-epoch2-resume-20261008-C1-first-local-failure-metadata-audit-v1.json',
        HERE / 'grpo31-TRAIN7-independent-epoch2-resume-20261008-acting-held-service-template-v2.json']
    texts = {str(p.relative_to(ROOT)): read(p) for p in paths}
    sources = {p: digest(raw) for p, raw in texts.items()}
    for p, raw in texts.items():
        if p.endswith('.py'):
            compile(ast.parse(raw), p, 'exec')
    head = texts['grpo_workstation_lab/adapters/native_current_head_capture_v1.py'].decode()
    finish = texts['grpo_workstation_lab/adapters/native_current_head_scheduler_finish_v1.py'].decode()
    startup = texts['grpo_workstation_lab/adapters/single5090_native_policy_site_v1/sitecustomize.py'].decode()
    checks = {
        'two_exact_full_row_pre_post_copies': head.count('raw_bytes(logits[row])') == 2,
        'same_native_logits_independent_FP32_full_row_head': 'row[token] - torch.logsumexp(row, dim=0)' in head,
        'exact_bytes_and_both_hashes_retained': 'before == after' in head and 'hashlib.sha256(before)' in head
            and 'hashlib.sha256(after)' in head,
        'unchanged_committed_token_and_raw_receipt_hash': 'raw_current_receipt_sha256' in head,
        'finish_installer_captures_current_resident_after': '_before, _after = frozen.before_request, frozen.after_request_finished' in finish,
        'BASE_head_installed_before_scheduler_finish': startup.index('install_head()') < startup.index('install_finish()'),
    }
    if not all(checks.values()):
        raise ValueError('Original exact observer/finish integration changed: ' + repr(checks))
    operand = dict(path=str(fixture), sha256=fixture_sha,
        request_body_sha256=digest(body_raw), request_bytes=len(body_raw),
        response_body_sha256=digest(response_raw),
        prompt_token_ids_sha256=digest(json.dumps(prompt, separators=(',', ':')).encode()),
        output_token_ids_sha256=digest(json.dumps(tokens, separators=(',', ':')).encode()),
        prompt_tokens=len(prompt), returned_output_tokens=len(tokens), original_controls=controls,
        request_body_unchanged=True, selected_before_profile_outcome=True,
        retained_full_raw_logits_available=False)
    preparation = dict(schema='grpo31_ACTING_observer_profile_source_preparation_v1',
        default_off=True, dispatch_admitted=False, source_sha256=sources, operand=operand,
        decision='Measure whether exact CURRENT observer copy/sync, SHA and witness fsync dominate the long ACTING calls.',
        modes=['original_control', 'wall', 'ranges'],
        original_sampler_HEAD_witnesses_and_terminal_retained=True,
        original_episode_deadline_seconds=1800, original_max_steps=60,
        episode_or_tool_execution=False, q_sampling_thinking_and_maxoutputs_unchanged=True,
        stage_interpretation={
            'independent_FP32_head_math_and_scalar_sync': 'Original FP32 cast/reduction, finite checks and scalar reads; CPU wall includes synchronization.',
            'full_row_copy_sync_numpy_bytes': 'Original full-row pre/post raw_bytes, includes prior GPU readiness and NumPy/tobytes; not a measured PCIe rate.',
            'full_row_SHA256_constructor': 'Full-row SHA update; tiny hexdigest formatting remains outside.',
            'source_file_read_and_SHA256': 'Original immutable service manifest read/hash and raw receipt read/hash remain present.',
            'witness_encode_write_flush_fsync': 'Original write body, including private-dir checks, JSON, exclusive open, write, flush and fsync.',
            'original_native_sampler_total': 'Unchanged native sampler call.',
            'CURRENT_observe_native_call_total': 'Includes nested stages; never sum overlapping total and component times.'},
        calibrated_cost=dict(source_null_timer_calls=1000,
            GPU_decision='Compare original_control vs wall on exact body and rendered tokens; ranges mode needs separately calibrated enclosing profiler.',
            fresh_single_request_service_for_each_mode=True,
            three_calls_maximum=True, per_call_deadline_seconds=120,
            setup_seconds=220, cleanup_seconds=45, outer_seconds=650,
            diagnostic_output_quota_MiB=128,
            original_controls_need_no_long_episode_budget_raise=True),
        source_hypothesis=dict(vocabulary_if_262144_BF16=262144, bytes_per_row_if_BF16=524288,
            two_copy_bytes_per_action_if_BF16=1048576,
            epoch2_completed_ACTING_outputs=48296, implied_two_copy_bytes_if_BF16=50642026496,
            measured_bandwidth_or_latency=False),
        GPU_dispatch_readiness=False,
        missing_root_preparation=[
            'Fresh diagnostic service identities/artifacts/ports and actual unchanged service.build outputs; never restart completed TRAIN episode identities.',
            'New source-pinned diagnostic startup/authority route replacing only BASE install_head import with this timing overlay; original admission/owner/cleanup guards remain.',
            'Root runtime admission file bound in actual service manifest with exact held prep SHA/body SHA/mode; queue lease and source closure authorize fresh singleton request.',
            'Bounded controller sending the exact archived UTF8 chat body once per fresh service, retaining native terminal, HTTP and all action witnesses; no tool execution.',
            'Original request/output token join and existing .02 mean/.10 max selected-head parity before any gain claim; represented prefix differences require local diagnosis.',
            'For ranges mode, bounded enclosing torch.profiler CPU/CUDA context and trace quota, with its added synchronization/overhead recorded separately.' ],
        admissions=dict(optimizer=False, K6=False, full_cycle=False, quality=False, performance=False))
    prep_path, prep_sha = save('preparation-v1.json', preparation)
    manifest = dict(schema='grpo31_ACTING_observer_profile_held_GPU_manifest_v1',
        default_off=True, dispatch_allowed=False, root_authorized_once=False,
        GPU_dispatch_readiness=False, preparation=dict(path=str(prep_path), sha256=prep_sha),
        resource_request=dict(physical_gpu_indices=[5], cpu_cores=9, math_threads=1,
            max_ram_gib=68, max_gpu_memory_mib=30000, max_seconds=650,
            GPUUUID_pending_root_lease=True),
        source_sha256={**sources, str(prep_path.relative_to(ROOT)): prep_sha},
        decision=preparation['decision'], command=None,
        cannot_enqueue_reason='Fresh source-pinned diagnostic startup, actual service.build equality and exact-body controller are not yet prepared.')
    manifest_path, manifest_sha = save('manifest-preparation-v1.json', manifest)
    save('source-audit-v1.json', dict(schema='grpo31_ACTING_observer_profile_source_audit_v1',
        checks=checks, source_sha256=sources,
        preparation=dict(path=str(prep_path), sha256=prep_sha),
        manifest_preparation=dict(path=str(manifest_path), sha256=manifest_sha),
        CPU=dict(affinity=[45], AS_limit_bytes=resource.getrlimit(resource.RLIMIT_AS)[0],
            read_bytes=read_bytes, max_read_bytes=READ_MAX,
            wall_seconds=time.monotonic()-began,
            peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024),
        arrays_or_model_payload_scans=False, GPU_HTTP_framework_service_calls=0,
        original_epoch2_C1_retained=True, pending_original_epochs=[2,3,4,5]))
    print(json.dumps(dict(preparation_sha256=prep_sha, manifest_preparation_sha256=manifest_sha,
        sources=len(sources), read_bytes=read_bytes, dispatch_ready=False)))


if __name__ == '__main__':
    main()
