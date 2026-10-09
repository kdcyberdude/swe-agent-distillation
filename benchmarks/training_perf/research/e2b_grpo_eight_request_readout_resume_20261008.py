"""Default-off CPU readout of the current bounded actual-q GRPO lifecycle.

The existing independent episode/objective/energy verifier is reused unchanged.
This binds the exact private eight-request transport and eight-step collector route.
Neither a zero-variance cycle nor a partial cycle certifies training quality.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import re
import signal
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
from e2b_offpolicy_admission_v1 import ARITHMETIC, PROTOCOL, load, require, sha

OBSERVER = HERE / 'e2b_reboot_committed_sampler_resume_20261008.py'
OBSERVER_SHA = '1bd67167d6746ddade39d4dd1c00a02cecfaec049dea6894ca92d7c90772ab74'
RUNNER = ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/vllm/v1/worker/gpu_model_runner.py'
RUNNER_SHA = '87c29d08c0bbf66993d8b984811e7325e35e6436242a773feb55ec88f16b2c51'
PROBE = HERE / 'e2b-grpo-session-resume-20261008-root-compute-owner-probe-v2.json'
PROBE_SHA = '05310173c9d8ec7b746d854e7b04a62e7e7c04b29891fdf47c14800f6209f6df'
PREVIOUS_PROBE = HERE / 'e2b-grpo-session-resume-20261008-root-compute-owner-probe-v1.json'
PREVIOUS_PROBE_SHA = 'ea3b9c9c11cba97146963d05cd874504f85f41b089ffb82e85336c1c30444fcf'
EXCLUDED_UUID = 'GPU-de4ab831-1ea8-9d1b-1077-336952bb134c'

STEP_COLLECTOR = HERE / 'e2b_eight_step_collector_v2_resume_20261008.py'
STEP_ENTRY = HERE / 'e2b_offpolicy_parent_eight_request_resume_20261008.py'
CHAT_CAPTURE = HERE / 'e2b_chat_capture_eight_request_resume_20261008.py'
CHAT_CAPTURE_SHA = 'e041c2d14a2b29780765946719d5a49dddc01480d50741bf28dd24dc409b8cde'
BUDGET = {'max_steps': 8, 'max_output_tokens': 512, 'tool_timeout_seconds': 30,
          'episode_timeout_seconds': 120, 'parent_timeout_seconds': 1200,
          'time_cap_graded_episode_guaranteed': False, 'synthetic_rewards_allowed': False}


def step_budget(record, packet):
    require(packet['rollout_budget'] == BUDGET and record['diagnostic_limits'] == {
        'max_output_tokens': 512, 'max_steps': 8, 'tool_seconds': 30}, 'Declared eight-step budget differs')
    count = record['episode']['model_calls']
    require(type(count) is int and 1 <= count <= 8
            and count == len(record['segments']) == len(record['density_calls']),
            'Every original acting call must fit the explicit eight-step cap')
    ending = record['episode']['exit']
    require(ending['exit_status'] in ('Submitted', 'LimitsExceeded', 'RepeatedFormatError')
            and type(ending['submission']) is str
            and (ending['exit_status'] != 'LimitsExceeded' or count == 8),
            'Only original normally closed/step-capped episodes can be graded; timeout is partial')
    require(type(record['complete_episode_seconds']) in (int, float)
            and math.isfinite(record['complete_episode_seconds']) and 0 < record['complete_episode_seconds'] <= 120
            and record['direct_source_sha256'].get(str(STEP_COLLECTOR)) == packet['source_sha256'][str(STEP_COLLECTOR)],
            'Original attempt cost/private collector source binding differs')
    policy = capture_policy(packet)
    directory = Path(record['environment_reset_id'])
    route = directory.parent / (directory.name + '-capture-route.json')
    require(record['direct_source_sha256'].get(str(CHAT_CAPTURE)) == CHAT_CAPTURE_SHA
        and record['direct_source_sha256'].get(str(route)) == sha(route),
        'Actual private chat capture module/route evidence missing')
    receipt = read(route)
    require(receipt['schema'] == 'e2b_eight_request_capture_route_v1' and receipt['binding'] == policy
        and receipt['worker_source'] == str(HERE / 'e2b_public_episode_worker_v1.py')
        and receipt['worker_source_sha256'] == packet['source_sha256'][receipt['worker_source']]
        and receipt['actual_Capture_global_is_private_class'] is True
        and receipt['actual_run_globals_are_private_worker'] is True
        and receipt['request_or_reward_arithmetic_changes'] is False,
        'Original private run Capture lookup/source route differs')
    return {'attempt_index': record['attempt_index'], 'model_calls': count,
            'closure': ending['exit_status'], 'complete_episode_seconds': record['complete_episode_seconds'],
            'reward_remains_original_binary_grader': True, 'hard_timeout_counted_as_reward': False,
            'capture_route': {'path': str(route), 'sha256': sha(route), 'binding': policy}}


def capture_policy(packet):
    policy = packet['chat_capture_policy']
    expected = {'module': str(CHAT_CAPTURE), 'module_sha256': CHAT_CAPTURE_SHA,
        'declared_class': 'e2b_chat_capture_eight_request_resume_20261008.Capture',
        'actual_class_module': '_e2b_eight_request_chat_capture',
        'original_source': str(HERE / 'e2b_chat_capture_v1.py'),
        'original_source_sha256': '65c1c3e677caaca6e637fc2656e7948475fd5ffe3f7c15bb7bea6139200ab290',
        'max_completed_acting_requests': 8, 'max_tokens_per_request': 512,
        'one_active_acting_request': True, 'neutral_sampler_terminal_body_unchanged': True,
        'sampler_or_model_arithmetic_changes': False}
    require(policy == expected and packet['source_sha256'].get(str(CHAT_CAPTURE)) == CHAT_CAPTURE_SHA
        and packet['source_sha256'].get(expected['original_source']) == expected['original_source_sha256'],
        'Exact sealed eight-request transport policy/source required')
    return policy


def committed(call, identity):
    """Check every raw row without interpreting discarded samples as actions."""
    valid, discarded = call['steps'], call['discarded_prefill_steps']
    require(type(valid) is list and type(discarded) is list and 0 < len(valid) <= 512
            and len(discarded) <= 32 and call['kind'] == 'e2b_actual_distribution_witness_v2'
            and call['committed_observer_sha256'] == OBSERVER_SHA
            and type(call['all_sampled_calls_recorded']) is int
            and call['all_sampled_calls_recorded'] == len(valid) + len(discarded)
            and call['all_passed'] is True and call['legacy_helper_changed'] is False,
            'Every pinned committed and discarded raw sampler call required')
    external, internal = call['engine_request_id'], call['internal_engine_request_id']
    require(isinstance(external, str) and isinstance(internal, str)
            and re.fullmatch(re.escape(external) + r'-[0-9a-f]{8}', internal)
            and type(call['worker_pid']) is int and call['worker_pid'] == identity['actor_worker_pid']
            and call['CUDA_VISIBLE_DEVICES'] == identity['actor_uuid']
            and type(call['request_seed']) is int, 'Actual worker/request/seed envelope differs')
    alias = identity['actor_alias'] if identity['adapter_sha256'] is not None else None
    prompt_sha = valid[0]['prompt_ids_sha256']
    require(isinstance(prompt_sha, str) and re.fullmatch('[0-9a-f]{64}', prompt_sha), 'Prompt digest missing')
    indices, ordering = [], []
    for is_discarded, records in ((False, valid), (True, discarded)):
        for index, step in enumerate(records):
            row = step['commit_observation']
            numbers = [row[name] for name in ('num_computed_tokens', 'optimistic_seq_len', 'request_num_tokens')]
            require(all(type(value) is int for value in numbers)
                    and 0 <= numbers[0] < numbers[1] <= numbers[2]
                    and row['discard'] is is_discarded and row['discard'] == (numbers[1] < numbers[2])
                    and type(row['row_index']) is int and row['row_index'] == 0
                    and row['worker_pid'] == call['worker_pid'] and row['request_id'] == internal
                    and row['source'] == str(RUNNER) and row['source_sha256'] == RUNNER_SHA
                    and row['scope'] == 'Actual native CPU discard mask at sampler call; checked unchanged after call'
                    and step['action_index'] == (None if is_discarded else index)
                    and (step['action_index'] is None if is_discarded else type(step['action_index']) is int)
                    and type(step['sampler_call_index']) is int,
                    'Native discard predicate/source/request/length/action index differs')
            require(step['external_engine_request_id'] == external and step['engine_request_id'] == internal
                    and type(step['actual_sampling_seed']) is int and step['actual_sampling_seed'] == call['request_seed']
                    and step['prompt_ids_sha256'] == prompt_sha
                    and step['lora_alias'] == alias
                    and (step['lora_id'] is None if alias is None else step['lora_id'] == identity['adapter_id'])
                    and type(step['sampled_token_id']) is int and type(step['vocabulary_size']) is int
                    and 0 <= step['sampled_token_id'] < step['vocabulary_size'], 'Every raw sample binding differs')
            requested, effective, branch = step['requested'], step['effective_used_fields'], step['actual_penalty_branch']
            require(step['density_basis'] == 'e2b_observed_neutral_distribution_v2' and step['passed'] is True
                    and step['full_vocab_logits_byte_equal'] is True and step['requested_and_effective_neutral'] is True
                    and isinstance(step['raw_FP32_logits_sha256'], str)
                    and re.fullmatch('[0-9a-f]{64}', step['raw_FP32_logits_sha256'])
                    and step['raw_FP32_logits_sha256'] == step['actual_TopKTopP_input_sha256']
                    and type(step['sampling_logprob']) in (int, float)
                    and math.isfinite(step['sampling_logprob']) and step['sampling_logprob'] <= 0
                    and step['sampling_logprob'] == step['raw_model_logprob'],
                    'Every committed/discarded raw distribution must remain finite and neutral')
            require(step['loaded_processors_observed'] == effective['logits_processors']
                    and branch['called'] is True and branch['no_penalties'] is True
                    and branch['returned_same_tensor'] is True and isinstance(branch['before_sha256'], str)
                    and re.fullmatch('[0-9a-f]{64}', branch['before_sha256'])
                    and branch['before_sha256'] == branch['after_sha256'], 'Original no-penalties branch differs')
            rows = step['raw_penalty_metadata']
            require(set(rows) == {'presence_penalties', 'frequency_penalties', 'repetition_penalties'}
                    and all(row['dtype'] == 'torch.float32' and re.fullmatch('[0-9a-f]{8}', row['bits_hex'])
                            and row['used_by_penalty_branch'] is False and isinstance(row['value_text'], str)
                            for row in rows.values()), 'Original inactive penalty metadata missing')
            legacy = step['legacy_capture_step']
            if step['legacy_capture_available']:
                require(legacy is not None and step['legacy_capture_error'] is None
                        and legacy['sampled_token_id'] == step['sampled_token_id']
                        and legacy['raw_model_logprob'] == step['raw_model_logprob'], 'Legacy observation differs')
            else:
                require(legacy is None and isinstance(step['legacy_capture_error'], str)
                        and step['legacy_capture_error'].startswith('ValueError: '), 'Legacy unavailable status hidden')
            require(requested == {'temperature': 1., 'top_p': 1., 'top_k': 0, 'min_p': 0.,
                        'presence_penalty': 0., 'frequency_penalty': 0., 'repetition_penalty': 1.}
                    and effective['temperature'] == 1 and effective['top_p'] is None and effective['top_k'] is None
                    and effective['no_penalties'] is True and effective['all_greedy'] is False
                    and not any(effective[key] for key in ('allowed_token_mask', 'bad_words', 'thinking_budget',
                        'speculative_tokens', 'structured_outputs', 'trace_decode', 'repetition_detection',
                        'allowed_token_ids_requested', 'bad_words_requested', 'extra_args')),
                    'Nonneutral discarded or committed distribution rejected')
            indices.append(step['sampler_call_index'])
            if not is_discarded:
                ordering.append(step['sampler_call_index'])
    require(sorted(indices) == list(range(len(indices))) and ordering == sorted(ordering),
            'Missing/repeated/reordered native sampler call')
    return {'engine_request_id': external, 'internal_engine_request_id': internal,
            'worker_pid': call['worker_pid'], 'committed_actions': len(valid), 'discarded_prefill_samples': len(discarded),
            'total_native_sampler_calls': len(indices), 'all_raw_rows_source_bound_and_neutral': True,
            'discarded_samples_counted_as_actions': False}


def committed_packet(job, packet):
    policy = packet['committed_sampler_policy']
    require(policy['observer'] == str(OBSERVER) and policy['observer_sha256'] == OBSERVER_SHA
            and policy['native_runner'] == str(RUNNER) and policy['native_runner_sha256'] == RUNNER_SHA
            and packet['source_sha256'].get(str(OBSERVER)) == OBSERVER_SHA
            and packet['source_sha256'].get(str(RUNNER)) == RUNNER_SHA
            and policy['max_discarded_prefill_calls'] == 32 and policy['all_raw_calls_retained'] is True
            and policy['only_nondiscarded_calls_are_actions'] is True
            and policy['all_committed_ID_and_terminal_checks_unchanged'] is True
            and policy['sampler_or_model_arithmetic_changes'] is False
            and policy['old_extra_prefix_mismatch_qualified'] is False,
            'Frozen prospective committed-sampler contract changed')
    overrides = packet['actor_overrides']
    require(overrides.count('--worker-extension-cls') == 1 and overrides[overrides.index('--worker-extension-cls') + 1]
            == 'e2b_reboot_committed_sampler_resume_20261008.CommittedCycleWitness', 'Actual actor observer class differs')
    binding, current = packet['graphics_epoch_rebinding'], packet['graphics_session']
    require(binding['root_compute_probe'] == {'path': str(PROBE), 'sha256': PROBE_SHA}
            and packet['source_sha256'].get(str(PROBE)) == PROBE_SHA, 'Exact root graphics epoch pin differs')
    probe = read(job / 'sources' / PROBE_SHA)
    old = binding['previous_qualified_identity']
    expected = {'pid': probe['pid'], 'start_ticks': probe['start_ticks'], 'UID': probe['uid'],
                'argv_sha256': probe['cmdline_sha256'], 'cwd': probe['cwd'], 'exe': probe['exe'],
                'boot_id': probe['boot_id']}
    require(probe['schema'] == 'e2b_root_exact_current_boot_compute_owner_probe_v2'
            and probe['exact_process_before_after'] == {'before': expected, 'after': expected}
            and probe['previous_probe'] == binding['previous_root_probe'] == {
                'path': str(PREVIOUS_PROBE), 'sha256': PREVIOUS_PROBE_SHA}
            and packet['source_sha256'].get(str(PREVIOUS_PROBE)) == PREVIOUS_PROBE_SHA
            and probe['compute_command'] == ['nvidia-smi',
                '--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory', '--format=csv,noheader']
            and type(probe['probe_began_wall_time_ns']) is int
            and probe['probe_began_wall_time_ns'] < probe['probe_finished_wall_time_ns'],
            'Archived root current boot/process/query and previous-probe lineage required')
    require(all(current[key] == value for key, value in expected.items())
            and all(current[key] == old[key] for key in ('UID', 'argv_sha256', 'cwd', 'exe'))
            and current['allowed_training_graphics_gpus'] == old['allowed_training_graphics_gpus'] == [0]
            and current['expected_sole_compute_uuid'] == old['expected_sole_compute_uuid'] == EXCLUDED_UUID
            and probe['sole_compute_UUID'] == EXCLUDED_UUID and probe['compute_GPU0_or_GPU2'] is False,
            'Exact graphics epoch/excluded GPU6 envelope differs')
    return {'root_compute_probe': binding['root_compute_probe'], 'identity': current,
            'previous_qualified_identity': old,
            'scope': 'Independent archived current boot/process envelope and unchanged qualified historical identity. No cross-boot PID identity inference. Live current process/start/boot and every owner snapshot remain unchanged source-bound runtime guards.'}


def read(path):
    path = Path(path)
    require(path.stat().st_size <= 64 * 2**20, 'Readout metadata exceeds64MiB')
    return json.loads(path.read_text())


def pin(link):
    require(sha(link['path']) == link['sha256'], 'Frozen readout dependency changed: ' + link['path'])
    return read(link['path'])


def admission(job, plan):
    expected = plan['expected']
    manifest, launch, receipt = [read(job / n) for n in ('job.json', 'launch.json', 'receipt.json')]
    require(str(job) == plan['job'] and job.name == manifest['label'] == receipt['label'] == expected['label'],
            'Exact prospectively selected GRPO job required')
    require(sha(job / 'job.json') == launch['job_sha256'] == expected['manifest']['sha256'],
            'Actual queued manifest changed')
    require(manifest['command'] == expected['command'] and launch['command'] == receipt['command']
            == [arg.replace('{output}', str(job / 'worker')) for arg in manifest['command']],
            'Actual unchanged lifecycle/packet/default-off argv differs')
    require(manifest['source_sha256'] == launch['source_sha256']
            and manifest['decision'] == launch['decision'] == receipt['decision'], 'Queue source/decision differs')
    for digest in set(manifest['source_sha256'].values()):
        require(sha(job / 'sources' / digest) == digest, 'Archived queue source changed')
    require(manifest['kind'] == 'diagnostic' and manifest['dispatch_allowed'] is True
            and manifest['environment'] == {} and manifest['diagnostic_timing'] is True
            and manifest['controlled_performance_comparison'] is False and manifest['automatic_promotion'] is False
            and manifest['candidate_state'] == 'provisional' and manifest['optimization_protocol'] == PROTOCOL,
            'Explicit provisional parallel diagnostic dispatch required')
    require(manifest['gpus'] == launch['gpus'] == receipt['gpus'] == [0, 2]
            and launch['uuids'] == expected['UUIDs'] and launch['cores'] == list(range(14))
            and manifest['cpu_threads'] == 14 and manifest['worker_threads'] == 4
            and manifest['max_ram_gib'] == 64 and manifest['timeout_seconds'] == 1200
            and manifest['max_gpu_memory_mib'] == {'0': 30000, '2': 22528},
            'Original actor/learner/collector partition or GPU/CPU/RAM/time caps differ')
    environment = launch['environment']
    require(environment['CUDA_VISIBLE_DEVICES'].split(',') == expected['UUIDs']
            and environment['CUDA_DEVICE_ORDER'] == 'PCI_BUS_ID'
            and all(environment[name] == '4' for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')),
            'Actual physical-device/math-thread environment differs')
    require(receipt['reason'] == 'completed' and receipt['timed_out'] is False
            and not receipt.get('resource_violation') and receipt['exit_code'] in (0, 1)
            and math.isfinite(receipt['wall_seconds']) and 0 < receipt['wall_seconds'] <= 1200,
            'Original queue cost/resource receipt failed; retain receipt without completion qualification')
    require(manifest['source_sha256'].get(expected['packet']['path']) == expected['packet']['sha256'],
            'Original packet pin changed')
    packet = read(job / 'sources' / expected['packet']['sha256'])
    require(packet['optimization_protocol'] == packet['identity']['optimization_protocol'] == PROTOCOL
            and packet['identity']['arithmetic_mode'] == ARITHMETIC
            and packet['qualification']['original_two_chat_correspondence_status'] == 'FAILED_UNCHANGED'
            and packet['qualification']['training_quality_qualified'] is False
            and packet['learner_sequence_max'] == 8192 and packet['task_id'] == 'fastapi_14301'
            and packet['seeds'] == list(range(731731, 731737)), 'Original protocol/TRAINtask/freshK6/scope differs')
    require(packet['rollout_budget'] == BUDGET and expected['entry']['path'] == str(STEP_ENTRY)
            and expected['command'][1] == str(STEP_ENTRY)
            and all(manifest['source_sha256'].get(str(path)) == packet['source_sha256'][str(path)]
                    for path in (STEP_ENTRY, STEP_COLLECTOR, CHAT_CAPTURE)), 'Prospective eight-step route/source missing')
    capture_policy(packet)
    require(all(manifest['source_sha256'].get(name) == value for name, value in packet['source_sha256'].items()),
            'Queue closure replaced a frozen packet dependency')
    for name in ('entry', 'root_admission'):
        link = expected[name]
        require(manifest['source_sha256'].get(link['path']) == link['sha256'], 'Current entry/root admission missing')
    root = expected['root_admission']
    review = read(job / 'sources' / root['sha256'])
    require(manifest['root_lifecycle_admission'] == root['path']
            and manifest['root_lifecycle_admission_sha256'] == root['sha256']
            and review['status'] == 'ADMITTED_BOUNDED_DIAGNOSTIC_CYCLE'
            and review['packet_sha256'] == expected['packet']['sha256']
            and review['automatic_promotion'] is False and review['training_quality_qualified'] is False,
            'Root lifecycle admission/source scope changed')
    return manifest, launch, receipt, packet


def roles(worker, launch):
    path = worker / 'cpu-partition-bindings.jsonl'
    if not path.exists():
        return {'spawned_groups': 0, 'adopted_owned_bindings': 0, 'receipt_present': False, 'receipt': None}
    require(path.stat().st_size <= 16 * 2**20, 'CPU role receipt exceeds16MiB')
    groups, members, rows, adopted, different = {}, {}, [], 0, 0
    for line in path.read_text().splitlines():
        require(len(line) <= 65536 and len(rows) < 10000, 'CPU role receipt bound exceeded')
        row = json.loads(line)
        if row['binding'] == 'spawned_group':
            keys = ('pid', 'ticks', 'ppid', 'pgid', 'sid', 'uid', 'cores', 'label')
            group = {key: row[key] for key in keys}
            label = group['label']
            expected = list(range(8)) if label in ('actor0', 'actor1') else (
                list(range(8, 12)) if label in ('update', 'restore') else [12, 13])
            require(label in ('actor0', 'actor1', 'update', 'restore') or label in {f'collector{i}' for i in range(6)},
                    'Unrecognized original spawned role')
            require(group['pid'] == group['pgid'] == group['sid'] and group['ppid'] == launch['pid']
                    and type(group['ticks']) is int and group['ticks'] > 0 and group['cores'] == expected
                    and group['sid'] not in groups, 'Spawned start/session/parent/CPU role differs')
            groups[group['sid']] = group
            members[group['pid']] = {key: group[key] for key in ('pid', 'ticks', 'ppid', 'pgid', 'sid', 'uid')}
        else:
            require(row['binding'] in ('live_spawned_session_descendant', 'adopted_anchored_session_descendant'),
                    'Unknown owned-session role evidence')
            identity, group = row['identity'], row['group']
            require(groups.get(identity['sid']) == group
                    and all(identity[key] == group[key] for key in ('sid', 'uid'))
                    and type(identity['ticks']) is int and identity['ticks'] >= group['ticks']
                    and identity['pid'] != group['pid'] and type(identity['pgid']) is int and identity['pgid'] > 0,
                    'Descendant must bind recorded start/session/user group')
            prior = members.get(identity['pid'])
            require(prior is None or all(prior[key] == identity[key] for key in ('ticks', 'sid', 'uid')),
                    'Recorded descendant process identity recycled')
            leader, anchor = row['recorded_leader_current'], row['prior_start_bound_session_anchor']
            require(type(anchor) is bool, 'Prior start-bound session anchor witness missing')
            if row['binding'] == 'live_spawned_session_descendant':
                require(leader is not None and all(leader[key] == group[key] for key in ('pid', 'ticks', 'pgid', 'sid', 'uid')),
                        'Live recorded session leader identity differs')
            else:
                require(leader is None and (identity['pgid'] == group['pgid'] or anchor),
                        'New orphan PGID lacks source-bound prior session anchor')
                adopted += 1
            members[identity['pid']] = identity
            different += int(identity['pgid'] != group['pgid'])
        require(type(row['wall_time_ns']) is int and row['wall_time_ns'] > 0, 'CPU-role timestamp missing')
        rows.append(row)
    return {'spawned_groups': len(groups), 'labels': [g['label'] for g in groups.values()],
            'adopted_owned_bindings': adopted, 'different_PGID_session_bindings': different, 'receipt_present': True,
            'receipt': {'path': str(path), 'sha256': sha(path)},
            'scope': 'Actual recorded spawn/session/start/user and live-leader identity rechecked. Prior member/ancestor anchor and every live thread affinity are source-bound runtime guards; full ancestor tree and continuous thread history are not independently exported.'}


def assess(job, plan):
    _, launch, queue, packet = admission(job, plan)
    graphics = committed_packet(job, packet)
    worker = job / 'worker'
    binding = roles(worker, launch)
    rejection = read(worker / 'cpu-partition-rejection.json') if (worker / 'cpu-partition-rejection.json').exists() else None
    if not (worker / 'full-cycle-parent.json').exists():
        return {'schema': 'e2b_GRPO_resume_independent_readout_v1', 'status': 'NO_PARENT_REPORT_FAILURE_RETAINED',
                'queue_receipt': queue, 'CPU_role_bindings': binding, 'CPU_role_rejection': rejection,
                'graphics_epoch_binding': graphics, 'committed_sampler_accounting': {'completed_episode_calls': [],
                    'scope': 'No complete episode observed; no missing sampler/action correspondence qualification.'},
                'complete_cycle_mechanics_supported': False, 'whole_model_backward_observed': False,
                'original_saved_onpolicy_status': 'FAILED_UNCHANGED', 'automatic_promotion': False,
                'training_quality_qualified': False, 'balanced32k_qualified': False,
                'whole_cycle_performance_qualified': False, 'scope': 'Source/launch admission only; missing parent report cannot complete the goal.'}
    parent = read(worker / 'full-cycle-parent.json')
    require(math.isfinite(parent['complete_parent_wall_seconds']) and 0 < parent['complete_parent_wall_seconds'] <= 1200
            and parent['peak_process_RSS_bytes'] <= 56 * 2**30 and parent['Docker_memory_cap_bytes'] == 8 * 2**30
            and parent['cycle_id'] == packet['cycle_id'], 'Original parent wall/RSS/Docker/cycle scope failed')
    require(parent['lifecycle_order'] == 'original: actor resident during learner update/export; fresh actor reload then fresh Adam/RNG restore'
            and parent['original_onpolicy_correspondence_gate_enforced'] is False,
            'Original lifecycle order or explicit offpolicy identity changed')
    basis = load(plan['basis_reader']['path'], '_e2b_GRPO_resume_independent_basis')
    # The existing verifier hashes the same immutable archives again. Reuse the
    # stat-guarded streaming digest cache rather than loading large proofs twice.
    basis.sha = sha
    original_episode = basis.episode
    sampler_calls = []
    step_receipts = []
    def observed_episode(record, runtime_packet, core):
        step_receipt = step_budget(record, runtime_packet)
        calls = [committed(call, runtime_packet['identity']) for call in record['density_calls']]
        observation = original_episode(record, runtime_packet, core)
        sampler_calls.extend({'attempt_index': record['attempt_index'], **call} for call in calls)
        step_receipts.append(step_receipt)
        return observation
    basis.episode = observed_episode
    result = basis.detailed(job)
    complete = result['status'] == 'full_cycle_mechanics_supported'
    if complete:
        require(binding['receipt_present'] and binding['labels'] == [
            'actor0', *[f'collector{i}' for i in range(6)], 'update', 'actor1', 'restore']
            and rejection is None and parent['cycle']['fresh_attempts'] == parent['cycle']['new_tool_attempts'] == 6,
            'Whole lifecycle requires every original spawned role and no CPU rejection')
    actions = sum(row['action_tokens'] for row in result['observations'])
    require(sum(row['committed_actions'] for row in sampler_calls) == actions,
            'Every completed actual action must bind one nondiscarded sampler call')
    parent_seconds = parent['complete_parent_wall_seconds']
    result.update(schema='e2b_GRPO_resume_independent_readout_v1',
        complete_cycle_mechanics_supported=complete, CPU_role_bindings=binding, CPU_role_rejection=rejection,
        graphics_epoch_binding=graphics,
        committed_sampler_accounting={'completed_episode_calls': sampler_calls,
            'completed_episode_committed_actions': sum(row['committed_actions'] for row in sampler_calls),
            'completed_episode_discarded_prefill_samples': sum(row['discarded_prefill_samples'] for row in sampler_calls),
            'completed_episode_total_native_sampler_calls': sum(row['total_native_sampler_calls'] for row in sampler_calls),
            'scope': 'Every raw row of each independently verified completed episode. Failed/unfinished calls are not completed actions and remain failure evidence. Native before/after metadata equality and mask production are source-bound runtime checks; stored masks/sequence/request/distribution fields are independently rechecked.'},
        failure_lineage=plan['failure_lineage'],
        whole_cycle={'queue_elapsed_seconds': queue['wall_seconds'], 'parent_including_admission_startups_cleanup_seconds': parent_seconds,
            'rollout_update_export_two_reloads_seconds': parent.get('cycle', {}).get('complete_wall_seconds'),
            'completed_actual_action_tokens': actions, 'completed_attempt_action_tokens_per_parent_second': actions / parent_seconds,
            'learning_updates_per_parent_second': result['optimizer_updates'] / parent_seconds if complete and result['optimizer_updates'] else None,
            'controlled_performance_comparison': False, 'parallel_diagnostic_contention': True,
            'time_or_energy_to_equivalent_quality': None},
        original_saved_onpolicy_status='FAILED_UNCHANGED', automatic_promotion=False,
        whole_cycle_performance_qualified=False, physical_limit_proven=False,
        current_whole_model_backward_numerically_qualified=False,
        proof_limit='Actual q/chat/grader/reward/masks/intervals/energy/source and lifecycle records are independently checked. Complete current p/gradient/Adam/RNG proof arrays are not exported; their retained runtime assertions cannot independently qualify whole-model arithmetic or training quality.')
    rewards = [row['reward'] for row in result['observations']]
    genuine_variance = complete and len(rewards) == 6 and len(set(rewards)) > 1
    result.update(rollout_budget=BUDGET, eight_step_episode_receipts=step_receipts,
        genuine_nonzero_variance_group_observed=genuine_variance,
        objective_preserving_nonzero_update_mechanics_supported=(genuine_variance and result['optimizer_updates'] == 1
            and result['whole_model_backward_observed'] and result['fresh_restore_verified']),
        old_two_step_cycle_is_performance_comparator=False,
        old_zero_variance_group_relabelled=False, new_workload_speed_gain=None)
    result['evidence_sha256'].update({str(job / 'launch.json'): sha(job / 'launch.json'), str(plan['expected']['packet']['path']): plan['expected']['packet']['sha256']})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--job', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    if not args.run:
        print(json.dumps({'status': 'prepared_only', 'GPU_calls': 0, 'framework_imports': 0, 'current_outcome_reads': 0}))
        return
    require(args.plan and args.job and args.output, 'Explicit root-admitted readout plan/job/fresh output required')
    began = time.monotonic()
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('GRPO CPU120s bound')))
    signal.alarm(120)
    resource.setrlimit(resource.RLIMIT_AS, (2 * 2**30, 2 * 2**30))
    plan = read(args.plan)
    require(plan['schema'] == 'e2b_GRPO_resume_CPU_readout_plan_v1' and plan['dispatch_admitted'] is True
            and plan['default_off'] is False, 'Default-off CPU readout requires explicit root admission')
    for path, digest in plan['source_sha256'].items():
        require(sha(path) == digest, 'Readout/helper source changed: ' + path)
    require(sha(plan['basis_reader']['path']) == plan['basis_reader']['sha256'], 'Frozen basis reader source changed')
    report = assess(args.job.resolve(), plan)
    require('torch' not in sys.modules and 'pynvml' not in sys.modules, 'CPU readout imported a GPU/framework library')
    report['CPU_readout'] = {'seconds': time.monotonic() - began, 'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        'CPU_affinity': sorted(os.sched_getaffinity(0)), 'GPU_calls': 0, 'framework_imports': 0,
        'reader_sha256': sha(__file__), 'admitted_CPU_plan_sha256': sha(args.plan)}
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
    signal.alarm(0)
    print(json.dumps({'status': report['status'], 'complete_cycle_mechanics_supported': report['complete_cycle_mechanics_supported'],
        'optimizer_updates': report.get('optimizer_updates'), 'original_saved_onpolicy_status': 'FAILED_UNCHANGED', 'automatic_promotion': False}))


if __name__ == '__main__':
    main()
