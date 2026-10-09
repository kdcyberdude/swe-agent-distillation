"""Default-off CPU handoff of one root-admitted complete six-epoch BASE group."""
import argparse
import ast
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import signal
import time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREP = HERE / 'grpo31-base-remaining-K6-handoff-resume-20261008-preparation-v1.json'
ADMITTED = HERE / 'grpo31-base-remaining-K6-handoff-resume-20261008-admitted-plan-v2.json'
OUTPUT = HERE / 'grpo31-base-remaining-K6-handoff-resume-20261008-artifacts-v1'
RECORDS = ROOT / 'grpo_workstation_lab/adapters/resum_grpo_training_v1.py'
MATH = ROOT / 'benchmarks/resum_training.py'
BINDER = HERE / 'grpo31_base_epoch_group_resume_20261008.py'
HEAD_MODE = 'shared_native_backbone_independent_current_head'
SEEDS = list(range(2026092900, 2026092906))
SOURCE_PINS = {
    str(RECORDS): '6000ec1d23435317725da38518dae4299c07a5a93024611a13c023af2b6015b9',
    str(MATH): '09a7985c4034309116c53cead0fef7378fa3d4500ba41422133e5d4bf7de4fb7',
    str(BINDER): '43a7b1527da1875691043af27e6852b5bba2e64b215069d36a6870ce606155fe'}


def require(value, message):
    if not value: raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as stream: return hashlib.file_digest(stream, 'sha256').hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def read(path): return json.loads(Path(path).read_text())


def descriptor(value):
    require(isinstance(value, dict) and set(value) == {'path', 'sha256'}
        and type(value['path']) is str and Path(value['path']).is_absolute()
        and type(value['sha256']) is str and len(value['sha256']) == 64
        and all(c in '0123456789abcdef' for c in value['sha256']), 'Concrete absolute root-pinned descriptor required')
    return value


def checked(value):
    descriptor(value); require(sha(value['path']) == value['sha256'], 'Direct admitted evidence changed')
    return read(value['path'])


def original_functions():
    for path, expected in SOURCE_PINS.items(): require(sha(path) == expected, 'Original CPU semantic source changed')
    namespace = {'BASE': Path('gemma-4-31b-it-qat-w4a16-ct'), 'math': math}
    nodes = [ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0)]
    for path, names in ((RECORDS, ('records_from_binding',)),
                        (MATH, ('rollout_advantages', 'compaction_denominators')),
                        (BINDER, ('epoch_identity',))):
        nodes.extend(node for node in ast.parse(path.read_text()).body
                     if isinstance(node, ast.FunctionDef) and node.name in names)
    namespace['require'] = require
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])), __file__, 'exec'), namespace)
    return namespace


def validate_group(group, functions):
    require(group.get('schema') == 'grpo31_BASE_per_attempt_epoch_group_v1'
        and group.get('status') == 'COMPLETE_K6_BASE_EPOCH_BINDING_ONLY'
        and group.get('synthetic') is False and group.get('partition') == 'train'
        and group.get('validation_only') is False and group.get('completed_attempts') == group.get('planned_rollouts') == 6
        and group.get('pending_attempts') == 0 and group.get('prespecified_seeds') == SEEDS
        and group.get('no_fake_common_epoch') is True and group.get('same_attempt_counted_once') is True
        and group.get('policy_version') == 'base'
        and all(group.get(key) is False for key in ('optimizer_admission', 'full_cycle_admission', 'quality_admission', 'automatic_promotion'))
        and 'binding' not in group, 'Actual complete original K6 BASE epochs; no common epoch or admission claims')
    epochs, episodes = group['per_attempt_epochs'], group['episodes']
    require(len(epochs) == len(episodes) == len(group['export_bindings']) == 6, 'All six original exports and epochs required')
    identities = []
    for index, (epoch, episode, link) in enumerate(zip(epochs, episodes, group['export_bindings'], strict=True)):
        descriptor({key: link[key] for key in ('path', 'sha256')}); descriptor(link['source_admission'])
        binding = epoch['binding']; policy = binding['policy']
        require(epoch['attempt_index'] == episode['rollout_index'] == index
            and epoch['seed'] == episode['seed'] == SEEDS[index]
            and epoch['binding_sha256'] == digest(binding)
            and policy == epochs[0]['binding']['policy']
            and policy['version'] == 'base' and policy['checkpoint'] == group['checkpoint_id']
            and episode['policy_checkpoint'] == group['checkpoint_id']
            and type(episode['resolved']) is bool and type(episode['reward']) is int
            and episode['reward'] == int(episode['resolved']), 'Original seed/BASE policy/per-attempt epoch/real reward changed')
        identities.append(functions['epoch_identity'](binding))
    require(len({digest(identity) for identity in identities}) == 6, 'Six distinct original ACTING/SUMMARY owner epochs required')
    records = functions['records_from_binding'](group, group['base_checkpoint_sha256'])
    require(records == group['records'], 'Original prepared masks/actions/raw behavior scores/rewards changed')
    for record in records:
        indices = [segment['resum_segment_index'] for segment in record['segments']]
        require(indices[0] == 0 and indices == sorted(indices), 'Original ordered compaction intervals from zero required')
        require(all(0 < count['input_tokens'] and 0 < count['output_tokens']
            and count['input_tokens'] + count['output_tokens'] <= 32768 for count in record['request_token_counts']),
            'Original combined32768 request limit unchanged')
    currents, cases = group['per_case_CURRENT'], group['all_agent_cases']
    require(len(currents) == len(cases) == group['total_raw_agent_calls'], 'Every original CURRENT call retained')
    request_ids, errors = set(), []
    for index, (case, current) in enumerate(zip(cases, currents, strict=True)):
        binding = epochs[case['rollout_index']]['binding']; verified = current['original_verification']
        p, q = current['current_native_logprobs'], case['server_scores']
        metrics = verified['strict_current_native_vs_behavior']
        require(case['segment_index'] == current['segment_index'] == index
            and case['BASE_epoch_sha256'] == current['BASE_epoch_sha256'] == digest(binding)
            and p == verified['current_native_logprobs'] and verified['verified_policy'] == binding['policy']
            and len(p) == len(q) == len(case['generated']) > 0
            and all(type(value) in (int, float) and math.isfinite(value) and value <= 0 for value in p + q)
            and metrics['strict_selected_actions_pass'] is True
            and metrics['thresholds_unchanged'] == {'mean_abs': .02, 'max_abs': .10}
            and verified['forced_sampling_logprobs_used_as_current'] is False
            and verified['original_behavior_scores_replaced'] is False
            and verified['shared_backbone_not_independent_full_policy_forward'] is True
            and verified['full_resident_weights_byte_equivalence_claim'] is False,
            'Exact earned native CURRENT/behavior/action/epoch proof required')
        descriptor(current['HTTP']); descriptor(current['capacity'])
        call_errors = [abs(a - b) for a, b in zip(p, q, strict=True)]
        require(sum(call_errors) / len(call_errors) <= .02 and max(call_errors) <= .10, 'Original per-call CURRENT thresholds unchanged')
        errors.extend(call_errors)
    for episode in episodes:
        ids = episode['request_ids']
        require(ids and len(ids) == len(set(ids)) and not request_ids.intersection(ids), 'Original HTTP requests counted once')
        request_ids.update(ids)
    require(len(errors) == group['total_raw_agent_actions'] and sum(errors) / len(errors) <= .02 and max(errors) <= .10,
        'Original complete-group CURRENT thresholds unchanged')
    return records, {'actions': len(errors), 'mean_abs': sum(errors) / len(errors), 'max_abs': max(errors),
        'thresholds': {'mean_abs': .02, 'max_abs': .10}}


def native_proof(group, group_link, root_link, records_sha):
    return dict(schema_version=1, kind='grpo31_BASE_epoch_CURRENT_reuse_v1', status='complete',
        complete_group_binding=group_link, group_source_admission=root_link, prepared_rollouts_sha256=records_sha,
        base_checkpoint_sha256=group['base_checkpoint_sha256'], policy_version='base', policy_checkpoint=group['checkpoint_id'],
        current_density_independently_recomputed=True, original_behavior_scores_replaced=False,
        optimizer_steps_during_native_collection=0, evidence_reused_from_earned_exports=True,
        density_mode=HEAD_MODE, per_attempt_epochs=group['per_attempt_epochs'],
        cases=[dict(rollout_id=case['rollout_id'], episode_segment_index=case['episode_segment_index'],
            segment_index=case['segment_index'], BASE_epoch_sha256=case['BASE_epoch_sha256'], density_mode=HEAD_MODE,
            actual_HTTP=current['HTTP'], capacity=current['capacity'], earned_export=group['export_bindings'][case['rollout_index']])
            for case, current in zip(group['all_agent_cases'], group['per_case_CURRENT'], strict=True)],
        CURRENT_scope=group['CURRENT_scope'], summary_density_qualified=False,
        independent_full_policy_forward_qualified=False, native_exact_backward_qualified=False)


def verify_native_reuse(proof, preparation, group, records_sha):
    functions = original_functions(); records, gate = validate_group(group, functions)
    expected = native_proof(group, preparation['complete_group_binding'], preparation['group_source_admission'], records_sha)
    require(proof == expected and preparation['source_model_sha256'] == group['base_checkpoint_sha256']
        and preparation['output_sha256'] == records_sha and preparation['all_six_original_attempts_still_denominator'] is True
        and preparation['bound_source_graph_verified_once'] is True, 'Exact source-admitted earned CURRENT reuse proof required')
    values = {(case['rollout_id'], case['episode_segment_index']): current['current_native_logprobs']
        for case, current in zip(group['all_agent_cases'], group['per_case_CURRENT'], strict=True)}
    require(len(values) == group['total_raw_agent_calls'] and sum(map(len, values.values())) == gate['actions'],
        'Every original call/action contributes once to the native learner values')
    return values, gate


def payloads(spec, group):
    functions = original_functions(); records, gate = validate_group(group, functions)
    require(group['instance_id'] == spec['instance_id'] and group['base_checkpoint_sha256'] == spec['base_checkpoint_sha256']
        and group['per_attempt_epochs'][0]['binding']['policy'] == spec['policy']
        and group['export_bindings'][:2] == spec['earned_export_prefix'], 'Original task/BASE and earned attempts0/1 changed')
    rows = [SimpleNamespace(task_id=row['task_id'], rollout_id=row['rollout_id'], reward=row['reward'],
        segments=[SimpleNamespace(resum_segment_index=segment['resum_segment_index'], action_count=sum(segment['action_mask']))
                  for segment in row['segments']]) for row in records]
    advantages = functions['rollout_advantages'](rows); denominators, intervals = functions['compaction_denominators'](rows)
    require(sum(denominators.values()) == gate['actions'] and bool(denominators), 'Original per-interval action denominators retained')
    genuine = any(advantages.values())
    require(genuine == group['genuine_nonzero_reward_variance'], 'Actual original population-variance branch changed')
    return records, dict(status='GENUINE_MIXED_REWARD_K6_CPU_HANDOFF_ONLY' if genuine else 'GENUINE_ZERO_VARIANCE_K6_NO_UPDATE',
        rewards=[row['reward'] for row in records], advantages=[advantages[(row['task_id'], row['rollout_id'])] for row in records],
        nonempty_compaction_intervals=intervals, calls=len(group['all_agent_cases']), actions=gate['actions'],
        CURRENT_gate=gate, optimizer_steps=0, optimizer_admission=False, quality_admission=False,
        genuine_nonzero_reward_variance=genuine, learner_framework_preflight_complete=False,
        source_scope='Original earned ACTING native CURRENT head, shared backbone, original q and all six real rewards; SUMMARY density unqualified.')


def write(path, value):
    with path.open('x') as stream: json.dump(value, stream, indent=2, allow_nan=False); stream.write('\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--run', action='store_true')
    parser.add_argument('--plan', type=Path); parser.add_argument('--output', type=Path); args = parser.parse_args()
    if not args.run:
        print('{"status":"DEFAULT_OFF","GPU_calls":0,"optimizer_steps":0,"payload_reads":0}'); return
    began = time.monotonic(); os.sched_setaffinity(0, {46}); resource.setrlimit(resource.RLIMIT_AS, (2*2**30, 2*2**30))
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('K6 CPU handoff110s'))); signal.alarm(110)
    require(args.plan.resolve() == ADMITTED and args.output.resolve() == OUTPUT and not OUTPUT.exists(), 'Exact root plan and fresh output directory required')
    prepared, spec = read(PREP), read(args.plan)
    require(spec['dispatch_admitted'] is True and spec['default_off'] is False
        and set(spec) - set(prepared) == {'root_source_admission'}, 'Explicit root CPU handoff admission required')
    for key, value in prepared.items():
        if key not in ('dispatch_admitted', 'default_off', 'source_sha256', 'complete_group_binding'):
            require(spec[key] == value, 'Protected CPU handoff prespec changed')
    require(prepared['complete_group_binding'] is None, 'Held preparation only; no future outcome prespec')
    link = spec['complete_group_binding']; require(set(link) == {'path', 'sha256', 'source_admission'}, 'Actual complete K6 and root authority required')
    group_link = {key: link[key] for key in ('path', 'sha256')}; descriptor(group_link); descriptor(link['source_admission']); descriptor(spec['root_source_admission'])
    require(spec['source_sha256'] == {**prepared['source_sha256'], str(PREP): sha(PREP),
        spec['root_source_admission']['path']: spec['root_source_admission']['sha256']}, 'Exact CPU handoff source closure required')
    for path, expected in spec['source_sha256'].items(): require(sha(path) == expected, 'Frozen handoff source changed')
    checked(link['source_admission']); group = checked(group_link)
    contract = checked(spec['evaluation_contract'])
    require(spec['instance_id'] in {task['instance_id'] for collection in contract['partitions']['train']
        for task in collection['tasks']}, 'Actual task must remain in the original current TRAIN contract')
    records, result = payloads(spec, group)
    OUTPUT.mkdir(mode=0o700)
    rollouts_path = OUTPUT / 'prepared_rollouts.json'; write(rollouts_path, records)
    provenance = dict(schema_version=1, kind='resum_grpo_training_preparation_v1', source_model_sha256=group['base_checkpoint_sha256'],
        output_sha256=sha(rollouts_path), evaluation_contract_sha256=spec['evaluation_contract']['sha256'], learner_compatible=True,
        bound_source_graph_verified_once=True, all_six_original_attempts_still_denominator=True,
        complete_group_binding=group_link, group_source_admission=link['source_admission'],
        direct_source_sha256={**spec['source_sha256'], str(args.plan.resolve()): sha(args.plan),
            group_link['path']: group_link['sha256'], link['source_admission']['path']: link['source_admission']['sha256']})
    write(OUTPUT / 'prepared_provenance.json', provenance)
    proof = native_proof(group, group_link, link['source_admission'], provenance['output_sha256'])
    verify_native_reuse(proof, provenance, group, provenance['output_sha256'])
    write(OUTPUT / 'native_BASE_epoch_CURRENT_reuse.json', proof)
    result.update(schema='grpo31_BASE_complete_K6_original_learner_handoff_v1', complete_group_binding=link,
        prepared_rollouts={'path': str(rollouts_path), 'sha256': sha(rollouts_path)},
        source_sha256=spec['source_sha256'], plan_sha256=sha(args.plan),
        CPU_resources=dict(affinity=sorted(os.sched_getaffinity(0)), wall_seconds=time.monotonic()-began,
            peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024, GPU_calls=0, framework_imports=0))
    require(result['CPU_resources']['wall_seconds'] <= 110 and result['CPU_resources']['peak_RSS_bytes'] <= 2*2**30, 'CPU handoff resource bound exceeded')
    write(OUTPUT / 'handoff_result.json', result)
    print(json.dumps({key: result[key] for key in ('status', 'rewards', 'genuine_nonzero_reward_variance', 'optimizer_steps')}))


if __name__ == '__main__': main()
