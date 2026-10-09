"""Default-off stdlib readout of the prospective48-update Norm milestone."""
import argparse
import ast
import copy
from datetime import datetime, timezone
import hashlib
import inspect
import json
import os
from pathlib import Path
import resource
import sys
import threading
import time

import e2b_fused_norm_sft_readout_resume_20261008 as norm

joint, stats, quality = norm.joint, norm.stats, norm.quality
HERE, ROOT, require, argument = norm.HERE, norm.ROOT, norm.require, norm.argument
UPDATES, INPUT_TOKENS, TARGET_TOKENS = 48, 2195520, 37432
WORK = 8 * 2530043430322176
DERIVATIONS = {}


def derive(function, expressions, dictionary_values=None):
    """Clone a pinned helper with counted, reversible prospective substitutions."""
    original = ast.parse(inspect.getsource(function))
    replacements = [(ast.parse(a, mode='eval').body, ast.parse(b, mode='eval').body) for a, b in expressions]
    def transform(tree, pairs):
        counts = [0] * len(pairs)
        class Replace(ast.NodeTransformer):
            def visit(self, node):
                if isinstance(node, ast.expr):
                    for index, (left, right) in enumerate(pairs):
                        if ast.dump(node) == ast.dump(left):
                            counts[index] += 1; return copy.deepcopy(right)
                return super().visit(node)
        value = Replace().visit(copy.deepcopy(tree))
        require(counts == [1] * len(pairs), 'Prospective helper substitutions no longer unique')
        return value
    changed = transform(original, replacements)
    def dictionaries(tree, values, reverse=False):
        counts = {key: 0 for key in values}
        for node in ast.walk(tree):
            if isinstance(node, ast.Dict):
                for index, key in enumerate(node.keys):
                    if isinstance(key, ast.Constant) and key.value in values:
                        before, after = values[key.value]
                        if reverse:
                            before, after = after, before
                        require(isinstance(node.values[index], ast.Constant) and node.values[index].value == before,
                            'Prospective dictionary value differs')
                        node.values[index] = ast.Constant(after); counts[key.value] += 1
        require(all(count == 1 for count in counts.values()), 'Prospective dictionary key no longer unique')
        return tree
    changed = dictionaries(changed, dictionary_values or {})
    restored = dictionaries(copy.deepcopy(changed), dictionary_values or {}, True)
    restored = transform(restored, [(right, left) for left, right in replacements])
    require(ast.dump(restored) == ast.dump(original), 'Helper changed beyond declared48-update substitutions')
    namespace = dict(function.__globals__)
    exec(compile(ast.fix_missing_locations(changed), 'prospective48-source-derived-helper', 'exec'), namespace)
    DERIVATIONS[function.__name__] = {'source_sha256': hashlib.sha256(inspect.getsource(function).encode()).hexdigest(),
        'substitutions': expressions, 'dictionary_values': dictionary_values or {}, 'inverse_AST_exact': True}
    return namespace[function.__name__]


def verify_training(item, plan):
    function = derive(joint.verify_training, [
        ("argument(original, 'repeats') == '6'", "argument(original, 'repeats') == '48'"),
        ("len(result['aggregate']) == 6", "len(result['aggregate']) == 48"),
        ("scope['measured_batch_indices'] == list(range(6))", "scope['measured_batch_indices'] == list(range(6)) * 8"),
        ("len(rank_rows) == 7", "len(rank_rows) == 49"),
        ("max(0, index - 1)", "max(0, index - 1) % 6"),
        ("fixture['batches'][index]", "fixture['batches'][index % 6]"),
        ("aggregate['batch_index'] == index", "aggregate['batch_index'] == index % 6"),
        ("batch_sha[index]", "batch_sha[index % 6]"),
        ("loop['updates'] == 6", "loop['updates'] == 48"),
        ("loop['input_tokens'] == 274440", "loop['input_tokens'] == 2195520"),
        ("loop['target_tokens'] == 4679", "loop['target_tokens'] == 37432"),
        ("274440 / seconds", "2195520 / seconds"),
        ("4679 / seconds", "37432 / seconds"),
        ("seconds / 6", "seconds / 48"),
        ("2530043430322176", "20240347442577408")])
    return function(item, plan)


def state_inventory(item, expected):
    return derive(norm.state_inventory, [('value == 6.', 'value == 48.')], {'Adam_step': (6, 48)})(item, expected)


def admit(item, arm, prespec):
    joint.validate_receipt(item)
    require(str(item['path']) == prespec['jobs'][arm], 'Wrong prospective48 job')
    pin = prespec['manifests'][arm]
    manifest = quality.pinned(pin['path'], pin['sha256'])
    require(all(item['job'][key] == value for key, value in manifest.items()), 'Actual48 manifest differs')
    plan_path = argument(item['job']['command'], 'plan')
    require(plan_path == prespec['admitted_plans'][arm] and item['job']['command'] == [
        str(ROOT / 'benchmarks/.venv/bin/torchrun'), '--standalone', '--nproc-per-node=6', '--', norm.ENTRY,
        '--run', '--plan', plan_path, '--norm-arm', arm, '--output', '{output}'], 'Original48 launcher differs')
    plan, digest = joint.archived(item, plan_path)
    pin = prespec['preparations'][arm]
    preparation = quality.pinned(pin['path'], pin['sha256'])
    require(digest == prespec['admitted_plan_sha256'][arm] and plan['dispatch_admitted'] is True
        and plan['default_off'] is False and plan['hold_reason'] == prespec['admitted_hold_reason'][arm], 'Explicit48 admission differs')
    for key, value in preparation.items():
        if key not in ('dispatch_admitted', 'default_off', 'source_sha256', 'component_timing_admission'):
            require(plan[key] == value, 'Protected48 preparation differs: ' + key)
    metadata = prespec['admitted_metadata'][arm]
    require(set(metadata) == set(plan) - set(preparation) and all(plan[key] == value for key, value in metadata.items()),
        'Exact root48 metadata differs')
    require(set(metadata) == {'root_source_admission', 'root_source_admission_sha256'}, 'Unexpected48 admission fields')
    review_path = metadata['root_source_admission']
    _, review_digest = joint.archived(item, review_path)
    require(plan['source_sha256'][review_path] == review_digest == metadata['root_source_admission_sha256'], 'Root48 source review differs')
    require(all(plan['source_sha256'].get(path) == value for path, value in preparation['source_sha256'].items())
        and item['job']['source_sha256'] == dict(plan['source_sha256'], **{plan_path: digest}), 'Exact48 source closure differs')
    require(plan['schema'] == 'e2b_fused_norm_SFT_milestone48_preparation_v1' and plan['norm_arm'] == arm
        and plan['protocol'] == prespec['protocol'] and plan['quality_policy'] == prespec['quality_policy']
        and plan['target_policy'] == prespec['target_policy'] and plan['automatic_promotion'] is False,
        'Prospective48 protocol/quality/target scope differs')
    for key, value in preparation['resources'].items():
        require(item['job'][key] == value, 'Prospective48 resource allocation differs')
    require(item['job']['kind'] == 'performance' and item['job']['diagnostic_timing'] is False
        and item['job']['environment'] == {} and item['launch']['uuids'] == plan['uuids'], 'Controlled48 workload differs')
    expected, rows, layers = verify_training(item, plan)
    original = joint.original_arguments(item, plan)
    require(argument(original, 'quality-inputs') == prespec['quality_policy']['fixture']
        and argument(original, 'quality-inputs-sha256') == norm.QUALITY_SHA
        and item['quality'] == item['result']['heldout_quality'] and set(item['quality']) == {'initial', 'update48'},
        'Both48 arms require original matched native scorer')
    require(all(row['nonzero_lora_a_gradient_count'] > 0 for rank in rows for row in rank[2:]), 'Later48 LoRA A gradients absent')
    runtime = {label: [stats.read(item['path'] / f'worker/{prefix}-rank{rank}.json') for rank in range(6)]
        for label, prefix in (('norm', 'fused-norm-runtime'), ('pointer', 'pointer-product-runtime'),
            ('compact', 'compact-runtime'), ('composition', 'compact-pointer-runtime'))}
    derive(joint.verify_compact, [('layers * 7', 'layers * 49')])(runtime['compact'], 'compact', digest, original, rows, layers)
    norm.validate_norm(runtime['norm'], arm, plan, digest, True)
    if arm == 'fused':
        require(all(sum(count for key, count in value['calls'].items() if key.startswith('backward_')) == 239 * 49
            for value in runtime['norm']), 'Original49-pass norm VJP coverage differs')
    for rank, value in enumerate(runtime['pointer']):
        active = rank in (2, 3, 4)
        require(value['rank'] == rank and value['arm'] == 'pointer' and value['completed'] is True
            and value['plan_sha256'] == digest and value['actual_original_SFT_argv'] == original
            and (value['QK_calls'], value['dP_calls']) == ((layers * 98, layers * 49) if active else (0, 0)), 'Original48 pointer coverage differs')
        wanted = {(op, row['input_tokens'], (256, 2048, 1)) for op in ('QK', 'dP') for row in rows[rank]} if active else set()
        require({(r['operation'], r['tokens'], tuple(r['operand_stride'])) for r in value['live_layouts']} == wanted,
            'Original48 pointer geometry differs')
        value = runtime['composition'][rank]
        require(value['schema'] == 'e2b_compact_pointer_composition_runtime_v1' and value['rank'] == rank
            and value['arm'] == 'compact' and value['completed'] is True and value['plan_sha256'] == digest
            and value['entry_source_sha256'] == joint.ENTRY_SHA and value['original_SFT_delegations'] == 1
            and value['original_SFT_source_forks'] == 0 and value['pointer_products_enabled_in_both_arms'] is True
            and value['compact_backward_enabled'] is True and value['automatic_promotion'] is False, 'Original48 composition differs')
    # First operation/timing screens were earned before the prior6-update pilot.
    # Reuse its pinned qualification for unchanged sources instead of repeating
    # a component screen or requiring it to be a new48-job archive dependency.
    pin = prespec['previous_norm_admission']
    prior, prior_sha = joint.archived(item, pin['path'])
    require(plan['component_timing_admission'] is None and prespec['reuse_policy']['no_new_component_timing_claim'] is True
        and prior_sha == pin['sha256'] == plan['source_sha256'][pin['path']]
        and prior['schema'] == 'e2b_fused_norm_SFT_pilot_readout_v1' and prior['norm_training_quality_pilot_supported'] is True
        and prior['automatic_promotion'] is False and prior['original_strict_compact_numerical_qualified'] is False,
        'Precise prior6 qualification prerequisite differs')
    previous_runtime = prior['runtime_witnesses']['fused']
    require(previous_runtime['component_timing_admission'] == prespec['reuse_policy']['earned_component_timing']
        and [value['rank'] for value in previous_runtime['norm']] == list(range(6))
        and all(value['completed'] is True and value['norm_arm'] == 'fused' and value['candidate_active'] is True
            and value['entry_sha256'] == norm.ENTRY_SHA and value['kernel_sha256'] == plan['source_sha256'][plan['norm_kernel']]
            for value in previous_runtime['norm']), 'Prior6 source/kernel/runtime or earned timing binding differs')
    runtime['reused_prior6_qualification'] = {'path': pin['path'], 'sha256': prior_sha,
        'earned_component_timing': previous_runtime['component_timing_admission'], 'new_component_timing_claim': False}
    runtime['norm_numerical_admission'] = norm.numerical_admission(item, plan, prespec)
    return plan, expected, rows, runtime


def first_six(reference, item):
    derive(joint.compare_identity, [('IDENTITY', "tuple(key for key in IDENTITY if key != 'measurement_scope')")])(reference, item)
    old_scope, new_scope = reference['result']['measurement_scope'], item['result']['measurement_scope']
    require(old_scope['measured_batch_indices'] == list(range(6)) and new_scope['measured_batch_indices'] == list(range(6))*8
        and all(new_scope[key] == value for key, value in old_scope.items() if key != 'measured_batch_indices'),
        'Own first6 fixture/measurement scope differs beyond declared48 cycles')
    require(len(item['result']['aggregate']) == 48 and len(reference['result']['aggregate']) == 6, 'Own first6 reference coverage differs')
    for old, new in zip(reference['result']['per_rank'], item['result']['per_rank']):
        require(len(old['rows']) == 7 and len(new['rows']) == 49 and old['initial_adapter_sha256'] == new['initial_adapter_sha256'],
            'Own first6 initial state differs')
        for a, b in zip(old['rows'], new['rows'][:7]):
            require(all(a[key] == b[key] for key in joint.TRAJECTORY)
                and a['useful_linear_head_lora_ple_flops'] == b['useful_linear_head_lora_ple_flops']
                and a['algorithmic_attention_forward_and_backward_flops_estimate'] == b['algorithmic_attention_forward_and_backward_flops_estimate'],
                'Own first6 loss/full-gradient/work differs')
    for a, b in zip(reference['result']['aggregate'], item['result']['aggregate'][:6]):
        require(a['loss'] == b['loss'], 'Own first6 aggregate loss differs')
    return {'all42_loss_fullgradient_hash_rows_exact': True, 'all6aggregate_losses_exact': True,
        'UPDATE1_arrays': [joint.equal_files(reference['path'] / f'worker/rank{rank}.gradients.safetensors',
            item['path'] / f'worker/rank{rank}.gradients.safetensors') for rank in range(6)]}


def strict_population(left, right, description):
    result = quality.population(left, right, description)
    result['milestone_strict_point_and_upper95_below_margin'] = result['delta_nats_per_token'] < .01 and result['repo_bootstrap']['upper95_nats_per_token'] < .01
    result['original_helper_inclusive_rule_retained'] = True
    return result


def quality_analysis(pairs, references, fixture):
    records = {arm: {label: quality.quality_rows(value, fixture, norm.QUALITY_SHA)
        for label, value in item['quality'].items()} for arm, item in pairs.items()}
    for arm in ('native', 'fused'):
        initial = quality.quality_rows(references[arm]['quality']['initial'], fixture, norm.QUALITY_SHA)
        require(len(initial) == 66 and all(all(a[key] == b[key] for key in quality.RECORD_KEYS)
            for a, b in zip(initial, records[arm]['initial'])), 'Own initial66 native scores differ')
    require(records['native']['initial'] == records['fused']['initial'], 'Common initial66 scores differ')
    left, right = records['native']['update48'], records['fused']['update48']
    populations = {'expanded66': strict_population(left, right, 'Required48 milestone expanded66/43 repositories'),
        'fresh22': strict_population(left[44:], right[44:], 'Required48 milestone fresh22/20 repositories'),
        'old44': strict_population(left[:44], right[:44], 'Diagnostic48 milestone original44/23 repositories')}
    require([populations[key]['repo_bootstrap']['clusters'] for key in ('expanded66', 'fresh22', 'old44')] == [43, 20, 23],
        'Fixed48 quality populations differ')
    supported = all(populations[key]['milestone_strict_point_and_upper95_below_margin'] for key in ('expanded66', 'fresh22'))
    return {'both_required_population_gates_supported': supported, 'required_populations': ['expanded66', 'fresh22'],
        'populations': populations, 'raw_both_arm_initial_update48_records': records, 'all66initial_native_scores_exact_own_reference_and_between_arms': True,
        'physical_forward_calls_per_arm': 132, 'physical_forward_calls_total': 264, 'padding_forward_calls': 0,
        'scope': 'One seed48 updates/native teacherforced NLL; reused66 cohort, no new blind validation or repair/convergence test'}


def analyze(prespec):
    pin = prespec['previous_norm_admission']
    anchor = quality.pinned(pin['path'], pin['sha256'])
    require(anchor['schema'] == 'e2b_fused_norm_SFT_pilot_readout_v1' and anchor['norm_training_quality_pilot_supported'] is True
        and anchor['original_strict_compact_numerical_qualified'] is False and anchor['automatic_promotion'] is False,
        'Prior bounded Norm qualification differs')
    pairs, plans, states, runtime, references, links = {}, {}, {}, {}, {}, {}
    for arm in ('native', 'fused'):
        references[arm] = stats.load_job(Path(prespec['first6_reference_jobs'][arm]))
        for name in ('job.json', 'launch.json', 'receipt.json', 'worker/result.json', 'worker/quality.json'):
            path = references[arm]['path'] / name
            require(stats.sha(path) == anchor['evidence_sha256'][str(path)], 'Own6 source/result/score evidence changed')
        pairs[arm] = stats.load_job(Path(prespec['jobs'][arm]))
        plans[arm], expected, rows, runtime[arm] = admit(pairs[arm], arm, prespec)
        states[arm] = state_inventory(pairs[arm], expected)
        links[arm] = first_six(references[arm], pairs[arm])
    native, fused = pairs['native'], pairs['fused']
    joint.compare_identity(native, fused)
    require(joint.training_argv(plans['native']['sft_arguments']) == joint.training_argv(plans['fused']['sft_arguments']), 'Matched48 original argv differs')
    for key in ('gpus', 'cpu_threads', 'worker_threads', 'max_ram_gib', 'max_gpu_memory_mib', 'environment', 'timeout_seconds', 'kind', 'diagnostic_timing', 'decision'):
        require(native['job'][key] == fused['job'][key], 'Matched48 resources differ: ' + key)
    for key in ('boot_id', 'loaded_driver', 'uuids', 'environment', 'cores'):
        require(native['launch'][key] == fused['launch'][key], 'Matched48 actual environment differs: ' + key)
    require(datetime.fromisoformat(native['receipt']['finished_utc']) <= datetime.fromisoformat(fused['launch']['started_utc'])
        and sum(item['receipt']['wall_seconds'] for item in pairs.values()) <= 480, 'Controlled48 arms overlap or exceed480s')
    fixture = quality.pinned(prespec['quality_policy']['fixture'], norm.QUALITY_SHA)
    scored = quality_analysis(pairs, references, fixture)
    target = quality.aggregate(scored['raw_both_arm_initial_update48_records']['native']['initial'])['nll'] - .01
    endpoints = {}
    for arm, item in pairs.items():
        final = quality.aggregate(scored['raw_both_arm_initial_update48_records'][arm]['update48'])['nll']
        step6 = references[arm]['quality']['update6']['score']['nll']
        require(step6 > target, 'Declared retained endpoint6 does not match predeclared target premise')
        endpoints[arm] = {'target_nll': target, 'retained_step6_nll': step6, 'update48_nll': final,
            'attained_at_observed48_endpoint': final < target,
            'observed48_training_seconds': item['result']['measured_loop']['seconds'], 'observed48_training_joules': item['result']['measured_loop']['joules'],
            'earliest_crossing_time_energy': 'UNKNOWN', 'true_first_passage_right_censored': False,
            'scope': 'Endpoint attainment gives an upper bound on some attainment by48; absence at48 cannot exclude earlier unobserved crossing. No lower bound>6 or exact time-to-equivalent-quality.'}
    loops = [item['result']['measured_loop'] for item in (native, fused)]
    return {'schema': 'e2b_fused_norm_milestone48_readout_v1', 'created_utc': datetime.now(timezone.utc).isoformat(),
        'status': 'MILESTONE48_BOTH_NATIVE_NLL_POPULATION_GATES_SUPPORTED' if scored['both_required_population_gates_supported'] else 'MILESTONE48_QUALITY_GATE_FAILED_OR_INCONCLUSIVE',
        'milestone48_training_quality_supported': scored['both_required_population_gates_supported'], 'automatic_promotion': False,
        'first6_reference_links': links, 'state_inventory': states, 'runtime_witnesses': runtime, 'quality': scored,
        'source_derived_helper_proofs': DERIVATIONS, 'cross_arm_diagnostics': norm.diagnostic_changes(native, fused, states),
        'gradient_payload_scope': 'Legacy final_gradient keys are UPDATE1 arrays exact own references. Update48 gradients are full100 concatenated preclip digests perrank, not retained arrays.',
        'performance': {'native_control': loops[0], 'fused_candidate': loops[1],
            'throughput_change_pct': 100 * (loops[1]['input_tokens_per_second'] / loops[0]['input_tokens_per_second'] - 1),
            'training_time_change_pct': 100 * (loops[1]['seconds'] / loops[0]['seconds'] - 1),
            'training_energy_change_pct': 100 * (loops[1]['joules'] / loops[0]['joules'] - 1),
            'scope': 'Raw maxrank48-update covering loop and sum6boardNVML energy; quality/setup/warmup/export excluded'},
        'observed_endpoint_target': endpoints, 'protocol': prespec['protocol'], 'useful_training_FLOPs': WORK,
        'original_strict_compact_numerical_qualified': False, 'original_compact_old44_quality': 'INCONCLUSIVE_UNCHANGED',
        'previous_sixupdate_fresh22_uncertainty': 'INCONCLUSIVE_UNCHANGED', 'hardware_limit_proven': False, 'GPU_calls': 0,
        'evidence_sha256': {str(path): stats.sha(path) for item in pairs.values() for path in
            [item['path'] / name for name in ('job.json', 'launch.json', 'receipt.json', 'worker/result.json', 'worker/quality.json')]},
        'limits': ['One seed,36traininginstances repeated8times; heldout66nativeNLL only, no repair/convergence/physics claim.',
            'Both48population gates are new declared tests; original6results and strict compact/profile failures remain unchanged.',
            'Repository bootstrap covers cohort sampling, not training-seed replication or guaranteed finite-sample confidence coverage.',
            'Retained Norm FP64 evidence covers four selected-pointer/dense-backward cases perarchitecture, not a universal combined compact-input gradient bound.',
            'Cross-arm floating losses/weights are diagnostic; arithmetic-changing Norm does not require equality. Own first6 trajectory/UPDATE1 arrays are mandatory exact.',
            'Only quality endpoints0/6/48 observed; minimum crossing time and energy unknown, no true first-passage censoring or interpolation.']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true'); parser.add_argument('--plan', type=Path); parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not args.run:
        print(json.dumps({'status': 'prepared_only', 'GPU_calls': 0, 'payload_reads': 0, 'framework_imports': [], 'automatic_promotion': False})); return
    require(args.plan and args.output and not args.output.exists(), 'Declare sealed48 readout and fresh output')
    prespec = stats.read(args.plan)
    require(prespec['dispatch_admitted'] is True and prespec['schema'] == 'e2b_fused_norm_milestone48_readout_preparation_v1', 'CPU48 readout not admitted')
    require(stats.sha(Path(__file__)) == prespec['reader_sha256'], 'CPU48 reader differs from prespec')
    for path, digest in prespec['source_sha256'].items():
        require(stats.sha(Path(path)) == digest, 'Frozen48 source/helper differs')
    os.environ['CUDA_VISIBLE_DEVICES'] = ''; os.sched_setaffinity(0, {46, 47})
    began, stop = time.monotonic(), threading.Event()
    def guard():
        while not stop.wait(.1):
            if time.monotonic()-began > 110 or resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024 > 2*1024**3:
                os._exit(86)
    watcher = threading.Thread(target=guard, daemon=True); watcher.start()
    result = analyze(prespec); stop.set(); watcher.join(timeout=1)
    require('torch' not in sys.modules and 'numpy' not in sys.modules, 'Framework entered48 stdlib readout')
    result['reader_plan_sha256'] = stats.sha(args.plan)
    result['CPU_resources'] = {'affinity': sorted(os.sched_getaffinity(0)), 'wall_seconds': time.monotonic()-began,
        'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024, 'framework_imports': [], 'GPU_calls': 0}
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False); stream.write('\n')
    print(json.dumps({'status': result['status'], 'output': str(args.output), 'CPU_resources': result['CPU_resources']}))


if __name__ == '__main__':
    main()
