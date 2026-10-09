"""Independent CPU readout of retained prospective E2B actual-q cycle records.

Reuses source-pinned chat/episode/density/energy helpers without loading models.
Actual p/gradient/restore summaries remain explicitly source-bound runtime
assertions where the worker did not export complete independent proof arrays.
"""
import argparse
import ast
import hashlib
import json
import math
from pathlib import Path
import struct
import time
from types import SimpleNamespace

from e2b_offpolicy_admission_v1 import ARITHMETIC, CORE, CORE_SHA, PROTOCOL, load
from e2b_public_episode_v1 import require, segments_from_calls, sha, train_tasks

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def read(path): return json.loads(Path(path).read_text())


def f32(value): return struct.unpack('<f', struct.pack('<f', value))[0]


def actual_q_hash(values):
    return hashlib.sha256(b''.join(struct.pack('<f', value) for value in values)).hexdigest()


def objective_helpers():
    # Execute only these two existing pure functions, never import the trainer.
    path = ROOT/'benchmarks/resum_training.py'
    tree = ast.parse(path.read_text())
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                 and node.name in ('rollout_advantages', 'compaction_denominators')]
    require(len(functions) == 2, 'Original reward/interval helper source changed')
    namespace = {'math': math}
    code = ast.Module(body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0), *functions], type_ignores=[])
    exec(compile(ast.fix_missing_locations(code), str(path)+':pure-readout', 'exec'), namespace)
    return SimpleNamespace(**{node.name: namespace[node.name] for node in functions})


def audit_calls(records, audit, steps):
    rows = [SimpleNamespace(task_id=r['task_id'], rollout_id=r['rollout_id'], reward=r['reward'],
              segments=[SimpleNamespace(**s, action_count=sum(s['action_mask'])) for s in r['segments']]) for r in records]
    helper = objective_helpers(); advantages = helper.rollout_advantages(rows)
    denominators, intervals = helper.compaction_denominators(rows)
    expected = {(r.task_id, r.rollout_id, i): (r, s) for r in rows for i, s in enumerate(r.segments)}
    require(audit['optimization_protocol'] == PROTOCOL and audit['original_correspondence_gate_enforced'] is False
            and audit['pre_update_action_contract_passed'] is True, 'Explicit provisional audit missing')
    require(audit['action_tokens'] == sum(s.action_count for _, s in expected.values()), 'All-action audit count changed')

    def phase(calls):
        observed = {(c['task_id'], c['rollout_id'], c['call_index']): c for c in calls}
        require(len(observed) == len(calls) and set(observed) == set(expected), 'Missing/duplicate actual audit calls')
        for key, (rollout, segment) in expected.items():
            row = observed[key]; advantage = advantages[(rollout.task_id, rollout.rollout_id)]
            q = [value for value, active in zip(segment.old_logprobs, segment.action_mask) if active]
            require(row['action_tokens'] == segment.action_count and row['behavior_q_f32_le_sha256'] == actual_q_hash(q),
                    'Actual behavior q/source mask changed')
            require(row['advantage'] == advantage and row['compaction_interval'] == segment.resum_segment_index
                    and row['compaction_action_count'] == denominators[(rollout.task_id, rollout.rollout_id, segment.resum_segment_index)]
                    and row['interval_count'] == intervals, 'Original reward/compaction weighting changed')
            for field in ('signed_log_ratio', 'actual_ratio'):
                require(all(type(x) in (float, int) and math.isfinite(x) for x in row[field].values()), 'Nonfinite ratio summary')
            require(-20 < row['signed_log_ratio']['min'] <= row['signed_log_ratio']['max'] < 20
                    and row['actual_ratio']['min'] > 0, 'Log-ratio clamp saturation or invalid ratio')
            for outlier in row['largest_abs_log_ratio_actions']:
                position = outlier['input_position']
                require(segment.action_mask[position] and outlier['q_logprob'] == f32(segment.old_logprobs[position])
                        and outlier['signed_log_ratio'] == f32(outlier['p_logprob']-outlier['q_logprob']), 'Retained worst action/source differs')
                clipped = (advantage > 0 and outlier['ratio'] > f32(1.2)) or (advantage < 0 and outlier['ratio'] < f32(.8))
                require(outlier['surrogate_clipped'] == clipped and outlier['active_contribution'] == (advantage != 0 and not clipped),
                        'Recorded surrogate selection differs')
            require(row['clipped_surrogate_actions'] + row['active_gradient_contribution_actions']
                    + row['zero_advantage_actions'] == row['action_tokens'], 'Surrogate contribution coverage differs')
        return {'calls': len(calls), 'action_tokens': sum(c['action_tokens'] for c in calls),
                'clipped_actions': sum(c['clipped_surrogate_actions'] for c in calls),
                'active_contribution_actions': sum(c['active_gradient_contribution_actions'] for c in calls)}

    evaluation = phase(audit['per_call']); informative = any(advantages.values())
    require(steps == int(informative), 'Equal actual rewards must skip update; informative group needs one step')
    loss = audit['actual_loss_diagnostics']
    if informative:
        require(loss['status'] == 'actual_objective_inputs_verified', 'Actual training-mode objective audit absent')
        training = phase(loss['per_call'])
        require(training['active_contribution_actions'] > 0, 'All informative contributions clipped')
    else:
        require(loss['status'] == 'zero_variance_skip_no_backward', 'Zero advantage incorrectly claims backward')
        training = None
    diagnostic = audit['mean_abs_logprob_error'] <= .02 and audit['max_abs_logprob_error'] <= .10
    require(audit['original_correspondence_passed'] == diagnostic, 'Original diagnostic status changed')
    return {'rewards': [r['reward'] for r in records], 'population_normalized_advantages': list(advantages.values()),
            'zero_variance_no_step': not informative, 'evaluation': evaluation, 'training': training,
            'original_current_group_correspondence_passed': diagnostic,
            'original_current_group_mean_error': audit['mean_abs_logprob_error'],
            'original_current_group_max_error': audit['max_abs_logprob_error'],
            'proof_scope': 'All actual q/masks/weights rechecked; current p/ratio/clipping full-vector summaries are source-bound runtime assertions with retained worst coordinates independently checked. Full p/gradient arrays were not exported.'}


def energy_readout(result, worker):
    original = load(HERE/'e2b_full_cycle_parent_v3.py', '_e2b_readout_energy_source')
    energy = load(HERE.parent/'energy.py', '_e2b_readout_energy')
    retained = result['board_energy']; uuids = retained['gpu_uuids']
    events = [json.loads(line) for line in (worker/'board-energy-boundaries.jsonl').read_text().splitlines()]
    require(events == retained['raw_boundaries'] and [event['index'] for event in events] == list(range(len(events))), 'Raw energy boundaries changed')
    board = object.__new__(energy.BoardEnergy); board.handles = dict.fromkeys(uuids)
    phases = object.__new__(original.PhaseEnergy); phases.sampler, phases.uuids, phases.errors = board, tuple(uuids), []
    measured = phases.interval(events)
    require(measured == retained['measured_runtime_cycle_energy'], 'Measured counter energy differs')
    for row in retained['nonoverlapping_interval_partition']:
        require(phases.interval(events[row['from_boundary']:row['to_boundary']+1]) == row['measured_board_energy'], 'Counter partition differs')
    for row in retained['phases']:
        require(row['before'] == events[row['before']['index']] and row['after'] == events[row['after']['index']]
                and phases.interval([row['before'], row['after']]) == row['measured_board_energy'], 'Phase energy differs')
    require(retained['complete_parent_energy'] is None, 'Pre-counter setup/report serialization energy cannot be invented')
    return {'measured_prefix': measured, 'semantic_cycle_completed': retained['completed'],
            'exclusive_phases': retained['phases'], 'complete_parent_energy': None,
            'scope': retained['scope'], 'raw_boundary_source': {'path': str(worker/'board-energy-boundaries.jsonl'), 'sha256': sha(worker/'board-energy-boundaries.jsonl')}}


def episode(record, packet, core):
    identity = packet['identity']; index = record['attempt_index']; directory = Path(record['environment_reset_id'])
    require(record['actor_identity'] == identity and record['cycle_id'] == packet['cycle_id']
            and record['seed'] == packet['seeds'][index] and record['task_id'] == packet['task_id'] in train_tasks()
            and record['reset_observed'] is True and record['tool_attempt'] is True, 'Actual TRAIN/reset/seed/actor binding differs')
    for path, digest in record['direct_source_sha256'].items(): require(sha(path) == digest, 'Actual episode source changed: '+path)
    calls = [json.loads(line) for line in (directory/'training_calls.jsonl').read_text().splitlines()]
    segments, counts = segments_from_calls(calls, identity=identity, rollout_id=record['rollout_id'])
    require(segments == record['segments'] and counts == record['request_token_counts'], 'Actor q/action/prompt masks differ')
    require(read(directory/'density-calls.json') == record['density_calls'] and len(segments) == len(record['density_calls']), 'Every acting call needs actual density witness')
    grader, reset = read(directory/'grader-result.json'), read(directory/'environment-reset.json')
    require(grader == record['verification'] and type(grader['resolved']) is bool
            and record['reward'] == float(grader['resolved']) and record['reward_source'].startswith('grader:')
            and reset['snapshot_sha256'] == record['snapshot_sha256'] == identity['snapshot_sha256']
            and reset['environment_reset_id'] == str(directory.resolve()), 'Actual grader/reset reward differs')
    require(grader.get('failure_stage') in (None, 'pytest', 'agent_patch_apply')
            and (grader.get('failure_stage') != 'pytest' or grader.get('pytest_exit_code') == 1), 'Infrastructure failure cannot earn reward')
    from e2b_chat_capture_v1 import parse_chat
    private = core._private()
    for call, segment, count in zip(record['density_calls'], segments, counts):
        private.verify_density_source(call, record['direct_source_sha256'])
        core.validate_observed_density(protocol=PROTOCOL, witness=call, prompt_ids=segment['input_ids'][:count['input_tokens']],
            returned_ids=segment['input_ids'][count['input_tokens']:], old_logprobs=segment['old_logprobs'][count['input_tokens']:],
            finish_reason=call['finish_reason'], stop_reason=call.get('stop_reason'), seed=call['request_seed'], identity=identity, request_id=call['engine_request_id'])
        terminal = read(call['engine_terminal_source']['path']); sampler_path = Path(call['sampler_source']['path'])
        prefix = str(sampler_path).removesuffix('.sampler.json'); http, tokenized = read(prefix+'.http.json'), read(prefix+'.tokenize.json')
        body, response = json.loads(http['request_utf8']), json.loads(http['response_utf8'])
        prompt, tokens, scores = parse_chat(body, response, terminal)
        require(http['HTTP_status'] == 200 and prompt == json.loads(tokenized['response_utf8'])['tokens']
                and prompt+tokens == segment['input_ids'] and [None]*len(prompt)+scores == segment['old_logprobs'], 'Raw chat/tokenize/terminal differs')
    return {'attempt_index': index, 'seed': record['seed'], 'rollout_id': record['rollout_id'], 'reward': record['reward'],
            'calls': len(segments), 'action_tokens': sum(c['output_tokens'] for c in counts), 'token_counts': counts,
            'snapshot_sha256': record['snapshot_sha256'], 'real_tool_grader_and_all_q_verified': True}


def detailed(job):
    began = time.monotonic(); job = Path(job).resolve(); worker = job/'worker'
    manifest, launch, receipt = (read(job/name) for name in ('job.json', 'launch.json', 'receipt.json'))
    require(manifest['source_sha256'] == launch['source_sha256'] and manifest['gpus'] == launch['gpus'] == receipt['gpus'] == [0, 2], 'Queue source/lease identity differs')
    for digest in set(manifest['source_sha256'].values()): require(sha(job/'sources'/digest) == digest, 'Archived queue source changed')
    packet_path = receipt['command'][receipt['command'].index('--packet')+1]
    packet = read(job/'sources'/manifest['source_sha256'][packet_path])
    require(packet['optimization_protocol'] == packet['identity']['optimization_protocol'] == PROTOCOL
            and packet['identity']['arithmetic_mode'] == ARITHMETIC, 'Explicit actual-q/new arithmetic identity required')
    result = read(worker/'full-cycle-parent.json')
    require(result['optimization_protocol'] == PROTOCOL and result['arithmetic_mode'] == ARITHMETIC
            and result['source_sha256'] == packet['source_sha256'] and result['original_saved_two_chat_correspondence_status'] == 'FAILED_UNCHANGED'
            and result['training_quality_qualified'] is False and result['balanced32k_qualified'] is False, 'Retained protocol/scope changed')
    runtime = read(worker/'runtime-packet.json') if (worker/'runtime-packet.json').exists() else None
    if runtime:
        differences = {key for key in runtime['identity'] if runtime['identity'][key] != packet['identity'].get(key)}
        require(differences <= {'actor_worker_pid', 'adapter_id'} and runtime['source_sha256'] == packet['source_sha256'], 'Frozen runtime identity changed')
    require(sha(CORE) == CORE_SHA, 'Completed arithmetic/core source changed'); core = load(CORE, '_e2b_readout_core')
    records = [read(path) for path in sorted(worker.glob('attempt*/e2b-episode.json'))]
    observations = [episode(record, runtime, core) for record in records]
    stopped = {row['pid'] for row in result['stopped_owned_processes']}
    final = result['final_resource_snapshot']
    cleaned = not result['cleanup_errors'] and not any(owner['pid'] in stopped for i in (0, 2) for owner in final['gpus'][str(i)]['owners'])
    report = {'schema': 'e2b_actual_offpolicy_cycle_independent_readout_v1', 'job': str(job),
        'status': 'partial_cycle_retained', 'parent_status': result['status'], 'error': result.get('error'),
        'optimization_protocol': PROTOCOL, 'arithmetic_mode': ARITHMETIC, 'queue_exit_code': receipt['exit_code'],
        'queue_wall_seconds': receipt['wall_seconds'], 'parent_wall_seconds': result['complete_parent_wall_seconds'],
        'fresh_attempts_completed': len(records), 'observations': observations, 'owned_cleanup_verified': cleaned,
        'phase_board_energy': energy_readout(result, worker), 'original_saved_onpolicy_status': 'FAILED_UNCHANGED',
        'training_quality_qualified': False, 'balanced32k_qualified': False, 'DRAM_bandwidth_GB_s': None,
        'per_token_clipped_surrogate_provisional': True, 'unbiased_trajectory_correction_claimed': False,
        'source_sha256': {str(path): sha(path) for path in (Path(__file__).resolve(), CORE, ROOT/'benchmarks/resum_training.py')},
        'evidence_sha256': {str(path): sha(path) for path in (job/'job.json', job/'launch.json', job/'receipt.json', worker/'full-cycle-parent.json')},
        'optimizer_updates': None, 'whole_model_backward_observed': False, 'fresh_restore_verified': False}
    if result['status'] == 'full_cycle_pass':
        require(receipt['exit_code'] == 0 and not receipt['timed_out'] and cleaned and len(records) == 6 and runtime, 'Incomplete receipt/cleanup/K6 cannot qualify')
        group = read(worker/'fresh-group.json')
        require(group['kind'] == core.GROUP_KIND and group['optimization_protocol'] == PROTOCOL and group['rollouts'] == records
                and group['actor_identity'] == runtime['identity'] and group['synthetic'] is False, 'Actual K6 group identity differs')
        require(len({r['environment_reset_id'] for r in records}) == len({r['seed'] for r in records}) == 6, 'Fresh independent resets/seeds required')
        update, restored, context = (read(worker/path) for path in ('update/learner-result.json', 'restore/learner-result.json', 'update/arithmetic-context.json'))
        require(context['arithmetic_mode'] == ARITHMETIC and context['completed'] and context['attention_calls_observed'] > 0, 'Actual arithmetic context absent')
        require(update['audit']['prepared_group_sha256'] == sha(worker/'fresh-group.json'), 'Learner audited a different prepared group')
        diagnostic = audit_calls(records, update['audit'], update['optimizer_steps'])
        if update['optimizer_steps']:
            require(math.isfinite(update['replicated_DDP_grad_norm_before_clip']) and update['replicated_DDP_grad_norm_before_clip'] > 0, 'Finite useful whole-model adapter gradient required')
        for link in (update['resume'], update['state_source']): require(sha(link['path']) == link['sha256'], 'Exported resume/state changed')
        adapter = Path(update['adapter_directory'])/'adapter_model.safetensors'
        require(sha(adapter) == update['adapter_sha256'] == restored['adapter_sha256'], 'Fresh restored adapter identity differs')
        actor = result['cycle']['actor_reload']
        require(actor['adapter_sha256'] == update['adapter_sha256'] and actor['actual_adapter_bytes_loaded'] is True
                and actor['adapter_projection_count'] == 50 and (not update['optimizer_steps'] or actor['actual_nonzero_B_bytes_loaded']), 'Fresh actor resident adapter proof missing')
        require(restored['adam_restored'] and restored['rank_rng_restored'] and restored['fresh_process']
                and restored['worker_pid'] != update['worker_pid'] and restored['optimizer_steps'] == update['optimizer_steps'], 'Independent Adam/RNG/fresh-process restoration absent')
        report.update(status='full_cycle_mechanics_supported', optimizer_updates=update['optimizer_steps'],
            whole_model_backward_observed=bool(update['optimizer_steps']), objective_audit=diagnostic,
            actor_reload_resident_bytes=actor, fresh_restore_verified=True,
            restore_proof_scope='Source-bound fresh-process runtime compared adapter/Adam/consumed-group/CPU-GPU RNG state exactly to retained update state; independently exported fresh-restore raw arrays are absent.',
            lifecycle_order=result['lifecycle_order'], output_adapter_sha256=update['adapter_sha256'])
        report['evidence_sha256'].update({str(p): sha(p) for p in (worker/'fresh-group.json', worker/'update/learner-result.json', worker/'restore/learner-result.json', worker/'update/arithmetic-context.json')})
    report['CPU_seconds'] = time.monotonic()-began
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('job', type=Path)
    args = parser.parse_args(); report = detailed(args.job)
    output = args.job/'independent-offpolicy-cycle-readout-v1.json'
    with output.open('x') as stream: json.dump(report, stream, indent=2, allow_nan=False); stream.write('\n')
    print(json.dumps({'path': str(output.resolve()), 'status': report['status'], 'attempts': report['fresh_attempts_completed'], 'updates': report['optimizer_updates']}))
