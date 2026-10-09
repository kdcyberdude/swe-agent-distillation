"""Default-off exact-trajectory readout of frozen-embedding leaf pruning.

The sole allowed bookkeeping change is the source-derived removed linear input
VJP work. Losses, LoRA gradients, adapters, Adam and final gradients remain exact.
"""
import argparse
import ast
from collections import Counter
import copy
from datetime import datetime, timezone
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
ENTRY = str(HERE / 'e2b_embedding_leaf_sft_v2_resume_20261008.py')
ENTRY_SHA = 'ec4133ddc30679b941cc02a975fbde5294ab26815386a6eb96fa49f96628503d'
DELETED_PER_TOKEN = 2 * 1536 * (35 * 256 + 8 * 256 + 256 + 256 + 2 * 32)
ORIGINAL_WORK = 2530043430322176


def verify_training(item, plan, arm):
    if arm == 'native':
        return joint.verify_training(item, plan)
    # Preserve the frozen helper's complete rank/objective/ROI checks. Only its
    # final fixed useful-work equality changes for the declared removed dX work.
    source = inspect.getsource(joint.verify_training)
    original = ast.parse(source)
    changed = copy.deepcopy(original)
    constants = [node for node in ast.walk(changed) if isinstance(node, ast.Constant) and node.value == ORIGINAL_WORK]
    require(len(constants) == 1, 'Original useful-work constant is not unique')
    constants[0].value = ORIGINAL_WORK - DELETED_PER_TOKEN * 274440
    restored = copy.deepcopy(changed)
    next(node for node in ast.walk(restored) if isinstance(node, ast.Constant)
        and node.value == ORIGINAL_WORK - DELETED_PER_TOKEN * 274440).value = ORIGINAL_WORK
    require(ast.dump(restored) == ast.dump(original), 'Training-reader helper changed beyond one ledger constant')
    namespace = dict(vars(joint))
    exec(compile(ast.fix_missing_locations(changed), 'declared-pruned-work-reader', 'exec'), namespace)
    return namespace['verify_training'](item, plan)


def exact_trajectory(reference, item, arm):
    joint.compare_identity(reference, item)
    require(len(item['result']['per_rank']) == len(reference['result']['per_rank']) == 6, 'Six exact ranks required')
    for old_rank, new_rank in zip(reference['result']['per_rank'], item['result']['per_rank']):
        require(old_rank['rank'] == new_rank['rank'] and len(old_rank['rows']) == len(new_rank['rows']) == 7,
            'Exact reference rank/update coverage differs')
        for old, new in zip(old_rank['rows'], new_rank['rows']):
            removed = DELETED_PER_TOKEN * new['input_tokens'] if arm == 'pruned' else 0
            for key in joint.TRAJECTORY:
                require(new[key] == old[key] - removed if key == 'useful_model_training_flops_estimate' else new[key] == old[key],
                    'Exact trajectory or declared ledger deletion differs: ' + key)
            require(new['useful_linear_head_lora_ple_flops'] == old['useful_linear_head_lora_ple_flops'] - removed
                and new['algorithmic_attention_forward_and_backward_flops_estimate']
                == old['algorithmic_attention_forward_and_backward_flops_estimate'], 'Removed work escaped original linear input VJP ledger')
    for old, new in zip(reference['result']['aggregate'], item['result']['aggregate']):
        for key in ('loss', 'batch_index', 'batch_sha256', 'input_tokens', 'target_tokens'):
            require(new[key] == old[key], 'Exact aggregate trajectory differs: ' + key)
        removed = DELETED_PER_TOKEN * new['input_tokens'] if arm == 'pruned' else 0
        require(new['useful_model_training_flops_estimate'] == old['useful_model_training_flops_estimate'] - removed,
            'Aggregate useful ledger deletion differs')


def leaf_witnesses(witnesses, arm, plan, digest, rows):
    require([value['rank'] for value in witnesses] == list(range(6)), 'Embedding leaf six-rank coverage differs')
    for rank, value in enumerate(witnesses):
        require(value['schema'] == 'e2b_embedding_leaf_SFT_runtime_v1' and value['leaf_arm'] == arm
            and value['completed'] is True and value['plan_sha256'] == digest and value['entry_sha256'] == ENTRY_SHA
            and value['original_methods_restored'] is True and value['original_SFT_source_forks'] == 0
            and value['original_selected_norm_delegations'] == 1 and value['automatic_promotion'] is False
            and value['existing_or_original_input_gradient_hooks_removed'] == 0 and value['observer_hooks_removed'] == 1
            and value['tensor_clones'] == value['tensor_references_retained_by_observer'] == value['pending_checkpoint_contexts'] == 0,
            'Leaf source/cleanup/observer witness differs')
        counts = value['calls']
        expected = {'enable_calls': 1, 'scope_eligible': 1, 'verified_nonreentrant_checkpoint_calls': 1,
            'verified_checkpointed_modules': 36,
            'suppressed_enable_calls' if arm == 'pruned' else 'original_enable_calls': 1}
        require(counts == expected, 'Actual factory leaf suppression/checkpoint contract escaped')
        actual = Counter()
        for record in value['embedding_outputs']:
            require(record['grad_enabled'] is True and record['requires_grad'] is (arm == 'native') and record['is_leaf'] is True
                and record['dtype'] == 'torch.bfloat16' and len(record['shape']) == 3
                and record['shape'][0] == 1 and record['shape'][2] == 1536
                and record['stride'] == [record['shape'][1] * 1536, 1536, 1]
                and type(record['calls']) is int and record['calls'] > 0, 'Actual frozen embedding output metadata differs')
            actual[record['shape'][1]] += record['calls']
        require(actual == Counter(row['input_tokens'] for row in rows[rank]), 'Original warmup and6 embedding forward calls differ')


def validate_receipt(item):
    # Queue preserves omitted optional metadata; derive only its documented
    # defaults after admit() has bound the exact manifest and archived plan.
    job, result = item['job'], item['result']
    require(job['kind'] == 'performance' and job.get('diagnostic_timing', False) is False
        and job.get('environment', {}) == {} and result is not None
        and result['diagnostic_timing'] is False and result['profiled_repetition'] is None
        and all(value != '--profile' and not value.startswith('--profile=') for value in job['command']),
        'Optional nondiagnostic queue defaults lack original source/workload guards')
    original = ast.parse(inspect.getsource(joint.validate_receipt))
    changed = copy.deepcopy(original)
    targets = [node for node in ast.walk(changed) if isinstance(node, ast.Subscript)
        and isinstance(node.value, ast.Name) and node.value.id == 'job'
        and isinstance(node.slice, ast.Constant) and node.slice.value == 'diagnostic_timing']
    require(len(targets) == 1, 'Original receipt diagnostic field is not unique')
    replacement = ast.parse("job.get('diagnostic_timing', False)", mode='eval').body
    class Replace(ast.NodeTransformer):
        def visit_Subscript(self, node):
            return copy.deepcopy(replacement) if node is targets[0] else self.generic_visit(node)
    changed = Replace().visit(changed)
    restored = copy.deepcopy(changed)
    calls = [node for node in ast.walk(restored) if isinstance(node, ast.Call)
        and ast.dump(node) == ast.dump(replacement)]
    require(len(calls) == 1, 'Derived diagnostic replacement is not unique')
    class Restore(ast.NodeTransformer):
        def visit_Call(self, node):
            return copy.deepcopy(targets[0]) if node is calls[0] else self.generic_visit(node)
    restored = Restore().visit(restored)
    require(ast.dump(restored) == ast.dump(original), 'Receipt gates changed beyond one optional field default')
    namespace = dict(vars(joint))
    exec(compile(ast.fix_missing_locations(changed), 'guarded-optional-queue-field-reader', 'exec'), namespace)
    namespace['validate_receipt'](item)


def admit(item, arm, prespec):
    require(str(item['path']) == prespec['jobs'][arm], 'Wrong future exact leaf pilot job')
    manifest_pin = prespec['manifests'][arm]
    manifest = quality.pinned(manifest_pin['path'], manifest_pin['sha256'])
    require(all(item['job'][key] == value for key, value in manifest.items()), 'Actual leaf manifest differs')
    plan_path = argument(item['job']['command'], 'plan')
    require(plan_path == prespec['admitted_plans'][arm] and item['job']['command'] == [str(ROOT / 'benchmarks/.venv/bin/torchrun'),
        '--standalone', '--nproc-per-node=6', '--', ENTRY, '--run', '--plan', plan_path, '--leaf-arm', arm,
        '--output', '{output}'], 'Exact leaf launcher differs')
    plan, digest = joint.archived(item, plan_path)
    preparation = quality.pinned(prespec['preparations'][arm]['path'], prespec['preparations'][arm]['sha256'])
    require(digest == prespec['admitted_plan_sha256'][arm] and plan['dispatch_admitted'] is True and plan['hold_reason'] is None,
        'Leaf pilot not explicitly admitted')
    for key, value in preparation.items():
        if key not in ('dispatch_admitted', 'hold_reason', 'source_sha256'):
            require(plan[key] == value, 'Frozen leaf preparation differs: ' + key)
    metadata = prespec['root_metadata'][arm]
    require(set(metadata) == {'root_independent_source_review', 'root_independent_source_review_sha256', 'gradient_payload_interpretation'}
        and all(plan[key] == value for key, value in metadata.items()), 'Exact declared root review/gradient metadata differs')
    review_path = metadata['root_independent_source_review']
    require(plan['source_sha256'].get(review_path) == metadata['root_independent_source_review_sha256'], 'Root review not pinned in executed closure')
    _, review_sha = joint.archived(item, review_path)
    require(review_sha == metadata['root_independent_source_review_sha256'], 'Archived root source review differs')
    require(all(key in metadata or key == 'root_admission' or key.startswith('root_admission_') for key in set(plan) - set(preparation))
        and all(plan['source_sha256'].get(path) == value for path, value in preparation['source_sha256'].items())
        and item['job']['source_sha256'] == dict(plan['source_sha256'], **{plan_path: digest}), 'Leaf source closure/admission fields differ')
    validate_receipt(item)
    for key, value in preparation['resources'].items():
        require(item['job'][key] == value, 'Leaf resource allocation differs: ' + key)
    require(item['job']['kind'] == 'performance' and item['job'].get('environment', {}) == {}
        and plan['leaf_arm'] == arm and plan['norm_arm'] == 'fused' and item['quality'] is None
        and 'heldout_quality' not in item['result'] and item['launch']['uuids'] == plan['uuids'], 'Leaf workload/quality/identity scope differs')
    expected, rows, layers = verify_training(item, plan, arm)
    original = joint.original_arguments(item, plan)
    require('--quality-inputs' not in original, 'Exact leaf pilot must reuse qualified quality without repeat')
    runtime = {label: [stats.read(item['path'] / f'worker/{prefix}-rank{rank}.json') for rank in range(6)]
        for label, prefix in (('leaf', 'embedding-leaf-runtime'), ('norm', 'fused-norm-runtime'),
            ('pointer', 'pointer-product-runtime'), ('compact', 'compact-runtime'), ('composition', 'compact-pointer-runtime'))}
    leaf_witnesses(runtime['leaf'], arm, plan, digest, rows)
    norm.validate_norm(runtime['norm'], 'fused', plan, digest, False)
    joint.verify_compact(runtime['compact'], 'compact', digest, original, rows, layers)
    for rank, value in enumerate(runtime['pointer']):
        active = rank in (2, 3, 4)
        require(value['rank'] == rank and value['arm'] == 'pointer' and value['completed'] is True
            and value['plan_sha256'] == digest and value['actual_original_SFT_argv'] == original
            and (value['QK_calls'], value['dP_calls']) == ((layers * 14, layers * 7) if active else (0, 0)), 'Original pointer coverage differs')
        wanted = {(operation, row['input_tokens'], (256, 2048, 1)) for operation in ('QK', 'dP') for row in rows[rank]} if active else set()
        require({(value['operation'], value['tokens'], tuple(value['operand_stride'])) for value in value['live_layouts']} == wanted,
            'Original pointer geometry differs')
        composed = runtime['composition'][rank]
        require(composed['schema'] == 'e2b_compact_pointer_composition_runtime_v1' and composed['rank'] == rank
            and composed['arm'] == 'compact' and composed['completed'] is True and composed['plan_sha256'] == digest
            and composed['entry_source_sha256'] == joint.ENTRY_SHA and composed['original_SFT_delegations'] == 1
            and composed['original_SFT_source_forks'] == 0 and composed['pointer_products_enabled_in_both_arms'] is True
            and composed['compact_backward_enabled'] is True and composed['automatic_promotion'] is False, 'Selected composition source route differs')
    return plan, expected, runtime


def analyze(prespec):
    admission = quality.pinned(prespec['selected_norm_admission']['path'], prespec['selected_norm_admission']['sha256'])
    require(admission['schema'] == 'e2b_fused_norm_SFT_pilot_readout_v1' and admission['norm_training_quality_pilot_supported'] is True
        and admission['original_strict_compact_numerical_qualified'] is False and admission['automatic_promotion'] is False,
        'Selected norm quality/state admission differs')
    reference = stats.load_job(Path(prespec['reference_job']))
    for name in ('job.json', 'launch.json', 'receipt.json', 'worker/result.json'):
        path = reference['path'] / name
        require(stats.sha(path) == admission['evidence_sha256'][str(path)], 'Selected norm reference evidence changed')
    pairs, plans, states, runtimes = {}, {}, {}, {}
    for arm in ('native', 'pruned'):
        pairs[arm] = stats.load_job(Path(prespec['jobs'][arm]))
        plans[arm], expected, runtimes[arm] = admit(pairs[arm], arm, prespec)
        exact_trajectory(reference, pairs[arm], arm)
        states[arm] = joint.verify_states(reference, pairs[arm], expected)
    native, pruned = pairs['native'], pairs['pruned']
    joint.compare_identity(native, pruned)
    require(joint.training_argv(plans['native']['sft_arguments']) == joint.training_argv(plans['pruned']['sft_arguments']), 'Matched original training argv differs')
    for key in ('gpus', 'cpu_threads', 'worker_threads', 'max_ram_gib', 'max_gpu_memory_mib', 'environment', 'timeout_seconds', 'kind', 'diagnostic_timing', 'decision'):
        native_value = native['job'].get(key, False if key == 'diagnostic_timing' else {}) if key in ('diagnostic_timing', 'environment') else native['job'][key]
        pruned_value = pruned['job'].get(key, False if key == 'diagnostic_timing' else {}) if key in ('diagnostic_timing', 'environment') else pruned['job'][key]
        require(native_value == pruned_value, 'Matched pair resource scope differs: ' + key)
    for key in ('boot_id', 'loaded_driver', 'uuids', 'environment', 'cores'):
        require(native['launch'][key] == pruned['launch'][key], 'Matched actual launch environment differs: ' + key)
    require(datetime.fromisoformat(native['receipt']['finished_utc']) <= datetime.fromisoformat(pruned['launch']['started_utc'])
        and sum(item['receipt']['wall_seconds'] for item in pairs.values()) <= 180, 'Matched exact leaf pair overlaps or exceeds180s')
    loops = [item['result']['measured_loop'] for item in (native, pruned)]
    return {'schema': 'e2b_embedding_leaf_exact_SFT_readout_v1', 'created_utc': datetime.now(timezone.utc).isoformat(),
        'status': 'EXACT_SELECTED_NORM_TRAJECTORY_AND_FULL_STATES_VERIFIED', 'all42_loss_gradient_rows_and6aggregate_losses_exact_both_arms': True,
        'full100adapters_all_rank400Adam100update1_gradient_payloads_bytes_exact_both_arms': True,
        'all_rank_update6_full100_parameter_gradient_digests_exact_both_arms': True,
        'update6_gradient_payload_files_retained': False,
        'all_rank_update6_gradient_sha256': {arm: [rank['rows'][6]['gradient_sha256'] for rank in item['result']['per_rank']]
            for arm, item in pairs.items()}, 'exact_states': states, 'runtime_witnesses': runtimes,
        'inherited_export_key_scope': 'exact_states ranks final_gradients is the legacy helper key for retained UPDATE1 payloads; final update6 gradients are bound by full100-parameter preclip row hashes and identical clipping source/norm, not separately exported arrays',
        'quality_reuse': {'eligible': True, 'native_quality_forward_calls': 0, 'selected_norm_admission_sha256': prespec['selected_norm_admission']['sha256'],
            'primary_pooled66': admission['quality']['populations']['expanded66'], 'fresh22_diagnostic': admission['quality']['populations']['fresh22'],
            'scope': 'Exact final selected norm adapters and full states; no new quality or broader population claim'},
        'useful_work': {'native': ORIGINAL_WORK, 'pruned': ORIGINAL_WORK - DELETED_PER_TOKEN * 274440,
            'removed_fixed_linear_input_VJP_per_token': DELETED_PER_TOKEN, 'removed_total': DELETED_PER_TOKEN * 274440,
            'different_useful_MFU_denominators_validated_separately': True},
        'performance': {'native': loops[0], 'pruned': loops[1],
            'throughput_change_pct': 100 * (loops[1]['input_tokens_per_second'] / loops[0]['input_tokens_per_second'] - 1),
            'training_time_change_pct': 100 * (loops[1]['seconds'] / loops[0]['seconds'] - 1),
            'training_energy_change_pct': 100 * (loops[1]['joules'] / loops[0]['joules'] - 1),
            'positive_throughput_gain': loops[1]['seconds'] < loops[0]['seconds'],
            'scope': 'Matched six-update rank-max covering loops/six-board NVML energy, zero heldout work'},
        'original_strict_compact_numerical_qualified': False, 'original_compact_old44_quality': 'INCONCLUSIVE_UNCHANGED',
        'automatic_promotion': False, 'hardware_limit_proven': False, 'GPU_calls': 0,
        'evidence_sha256': {str(path): stats.sha(path) for item in pairs.values() for path in
            [item['path'] / name for name in ('job.json', 'launch.json', 'receipt.json', 'worker/result.json')]},
        'limits': ['Exact one-seed six-update trajectory and state only; no convergence/repair/physics limit claim.',
            'Original SFT exports rankN.gradients.safetensors only at repetition1; no final-gradient payload file is implied by its inherited helper label.',
            'Native/pruned loops are compared within their matched no-quality pair. Prior norm pilot scored before ROI and is a state/quality reference only.',
            'Backward wall times include distributed waits/replay; no new DRAM/PCIe attribution or global hardware utilization closure.',
            'Removed dX work changes the source useful-work ledger; its nominal MFU is not an unchanged denominator or instruction count.',
            'Original compact strict failure, old44 inconclusive, fresh22 norm uncertainty and profile budget/coverage failures remain.']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true'); parser.add_argument('--plan', type=Path); parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not args.run:
        print(json.dumps({'status': 'prepared_only', 'GPU_calls': 0, 'payload_reads': 0, 'framework_imports': [], 'automatic_promotion': False})); return
    require(args.plan and args.output and not args.output.exists(), 'Declare sealed leaf readout and new output')
    prespec = stats.read(args.plan)
    require(prespec['dispatch_admitted'] is True and prespec['schema'] == 'e2b_embedding_leaf_readout_preparation_v1', 'Leaf CPU readout not admitted')
    require(stats.sha(Path(__file__)) == prespec['reader_sha256'], 'Leaf reader differs from prespec')
    for path, digest in prespec['source_sha256'].items():
        require(stats.sha(Path(path)) == digest, 'Frozen CPU helper/source changed')
    os.environ['CUDA_VISIBLE_DEVICES'] = ''; os.sched_setaffinity(0, {46, 47})
    began, stop = time.monotonic(), threading.Event()
    def guard():
        while not stop.wait(.1):
            if time.monotonic() - began > 110 or resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 > 2 * 1024**3:
                os._exit(86)
    watcher = threading.Thread(target=guard, daemon=True); watcher.start()
    result = analyze(prespec); stop.set(); watcher.join(timeout=1)
    require('torch' not in sys.modules and 'numpy' not in sys.modules, 'Framework entered stdlib reader')
    result['reader_plan_sha256'] = stats.sha(args.plan)
    result['CPU_resources'] = {'affinity': sorted(os.sched_getaffinity(0)), 'wall_seconds': time.monotonic() - began,
        'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024, 'framework_imports': [], 'GPU_calls': 0}
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False); stream.write('\n')
    print(json.dumps({'status': result['status'], 'output': str(args.output), 'CPU_resources': result['CPU_resources']}))


if __name__ == '__main__':
    main()
