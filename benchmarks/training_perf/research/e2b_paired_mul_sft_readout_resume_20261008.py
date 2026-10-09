"""Default-off exact six-update paired-MLP-multiply pilot readout.

All arithmetic/work/LoRA trajectories and complete saved states must reproduce
the selected norm reference. Quality is reused only after exact adapter state.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import resource
import sys
import threading
import time

import e2b_embedding_leaf_readout_resume_20261008 as exact

norm, joint, stats, quality = exact.norm, exact.joint, exact.stats, exact.quality
HERE, ROOT, require, argument = exact.HERE, exact.ROOT, exact.require, exact.argument
ENTRY = str(HERE / 'e2b_paired_mlp_mul_sft_resume_20261008.py')
ENTRY_SHA = '92958e2fad86fd50ae963d299380768fa08f339b72942add5b4bf73012b668fd'


def mul_witnesses(values, arm, plan, digest):
    require([value['rank'] for value in values] == list(range(6)), 'PairedMul six-rank coverage differs')
    for value in values:
        require(value['schema'] == 'e2b_paired_mul_SFT_runtime_v1' and value['mul_arm'] == arm
            and value['completed'] is True and value['candidate_active'] is (arm == 'paired')
            and value['plan_sha256'] == digest and value['entry_sha256'] == ENTRY_SHA
            and value['kernel_sha256'] == plan['source_sha256'][plan['mul_kernel']]
            and value['original_MLP_method_restored'] is True and value['original_selected_norm_delegations'] == 1
            and value['original_SFT_source_forks'] == 0 and value['forward_product_native'] is True
            and value['automatic_promotion'] is False, 'Original paired product/source/cleanup scope differs')
        calls = value['calls']
        if arm == 'native':
            require(calls == {}, 'Native control changed MLP arithmetic')
        else:
            require(set(calls) == {'forward_6144', 'forward_12288', 'backward_6144', 'backward_12288'}
                and all(type(count) is int for count in calls.values())
                and calls['backward_6144'] == 15 * 7 and calls['backward_12288'] == 20 * 7
                and 15 * 7 <= calls['forward_6144'] <= 15 * 14
                and 20 * 7 <= calls['forward_12288'] <= 20 * 14,
                'Full narrow/wide paired VJP coverage or original/single replay/fallback scope differs')


def admit(item, arm, prespec):
    joint.validate_receipt(item)
    require(str(item['path']) == prespec['jobs'][arm], 'Wrong prospective PairedMul pilot job')
    manifest_pin = prespec['manifests'][arm]
    manifest = quality.pinned(manifest_pin['path'], manifest_pin['sha256'])
    require(all(item['job'][key] == value for key, value in manifest.items()), 'Actual PairedMul manifest differs')
    plan_path = argument(item['job']['command'], 'plan')
    require(plan_path == prespec['admitted_plans'][arm] and item['job']['command'] == [str(ROOT / 'benchmarks/.venv/bin/torchrun'),
        '--standalone', '--nproc-per-node=6', '--', ENTRY, '--run', '--plan', plan_path, '--mul-arm', arm,
        '--output', '{output}'], 'PairedMul original launcher differs')
    plan, digest = joint.archived(item, plan_path)
    preparation = quality.pinned(prespec['preparations'][arm]['path'], prespec['preparations'][arm]['sha256'])
    require(digest == prespec['admitted_plan_sha256'][arm] and plan['dispatch_admitted'] is True and plan['default_off'] is False
        and plan['hold_reason'] == prespec['admitted_hold_reason'][arm],
        'PairedMul pilot lacks root admission')
    for key, value in preparation.items():
        if key not in ('dispatch_admitted', 'default_off', 'hold_reason', 'source_sha256', 'component_timing_admission'):
            require(plan[key] == value, 'Frozen PairedMul contract differs: ' + key)
    metadata = prespec['admitted_metadata'][arm]
    require(set(metadata) == set(plan) - set(preparation)
        and all(plan[key] == value for key, value in metadata.items()), 'Exact prospective root metadata differs')
    if 'root_independent_source_review' in metadata:
        review_path, review_digest = metadata['root_independent_source_review'], metadata['root_independent_source_review_sha256']
        require(plan['source_sha256'].get(review_path) == review_digest, 'Root review outside executed closure')
        _, archived_digest = joint.archived(item, review_path)
        require(archived_digest == review_digest, 'Archived root review differs')
    require(all(plan['source_sha256'].get(path) == value for path, value in preparation['source_sha256'].items())
        and item['job']['source_sha256'] == dict(plan['source_sha256'], **{plan_path: digest}), 'PairedMul source/admission closure differs')
    require(plan['component_timing_admission'] == prespec['component_timing_admission'], 'Prospective PairedMul complete component admission differs')
    component, component_sha = joint.archived(item, plan['component_timing_admission']['path'])
    require(component_sha == plan['component_timing_admission']['sha256'], 'PairedMul component evidence changed')
    # Exact result-specific eligibility contract is supplied and frozen before
    # new pilot metric assessment; this does not infer training gain from timing.
    require(component['schema'] == prespec['component_timing_contract']['schema']
        and component['status'] == prespec['component_timing_contract']['status']
        and all(component[key] is True for key in prespec['component_timing_contract']['required_flags'])
        and all(component[key] == value for key, value in prespec['component_timing_contract']['bindings'].items())
        and component['candidate_kernel_sha256'] == plan['source_sha256'][plan['mul_kernel']]
        and component['automatic_promotion'] is False and component['training_quality_qualified'] is False
        and component['training_speedup_inferred'] is False, 'PairedMul component timing eligibility differs')
    for key, value in preparation['resources'].items():
        require(item['job'][key] == value, 'PairedMul resource allocation differs: ' + key)
    require(item['job']['kind'] == 'performance' and item['job']['environment'] == {}
        and plan['mul_arm'] == arm and plan['norm_arm'] == 'fused' and item['quality'] is None
        and 'heldout_quality' not in item['result'] and item['launch']['uuids'] == plan['uuids'], 'Original selected norm/no-quality workload differs')
    expected, rows, layers = joint.verify_training(item, plan)
    original = joint.original_arguments(item, plan)
    require('--quality-inputs' not in original, 'PairedMul exact pilot must not repeat saved quality')
    runtime = {label: [stats.read(item['path'] / f'worker/{prefix}-rank{rank}.json') for rank in range(6)]
        for label, prefix in (('mul', 'paired-mul-runtime'), ('norm', 'fused-norm-runtime'),
            ('pointer', 'pointer-product-runtime'), ('compact', 'compact-runtime'), ('composition', 'compact-pointer-runtime'))}
    mul_witnesses(runtime['mul'], arm, plan, digest)
    norm.validate_norm(runtime['norm'], 'fused', plan, digest, False)
    require(all(sum(count for key, count in value['calls'].items() if key.startswith('backward_')) == 239 * 7
        for value in runtime['norm']), 'Selected norm per-pass VJP coverage changed')
    joint.verify_compact(runtime['compact'], 'compact', digest, original, rows, layers)
    for rank, value in enumerate(runtime['pointer']):
        active = rank in (2, 3, 4)
        require(value['rank'] == rank and value['arm'] == 'pointer' and value['completed'] is True
            and value['plan_sha256'] == digest and value['actual_original_SFT_argv'] == original
            and (value['QK_calls'], value['dP_calls']) == ((layers * 14, layers * 7) if active else (0, 0)), 'Selected pointer coverage differs')
        wanted = {(operation, row['input_tokens'], (256, 2048, 1)) for operation in ('QK', 'dP') for row in rows[rank]} if active else set()
        require({(value['operation'], value['tokens'], tuple(value['operand_stride'])) for value in value['live_layouts']} == wanted,
            'Selected pointer geometry differs')
        composed = runtime['composition'][rank]
        require(composed['schema'] == 'e2b_compact_pointer_composition_runtime_v1' and composed['rank'] == rank
            and composed['arm'] == 'compact' and composed['completed'] is True and composed['plan_sha256'] == digest
            and composed['entry_source_sha256'] == joint.ENTRY_SHA and composed['original_SFT_delegations'] == 1
            and composed['original_SFT_source_forks'] == 0 and composed['pointer_products_enabled_in_both_arms'] is True
            and composed['compact_backward_enabled'] is True and composed['automatic_promotion'] is False, 'Selected compact/pointer route differs')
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
    for arm in ('native', 'paired'):
        pairs[arm] = stats.load_job(Path(prespec['jobs'][arm]))
        plans[arm], expected, runtimes[arm] = admit(pairs[arm], arm, prespec)
        exact.exact_trajectory(reference, pairs[arm], 'native')
        states[arm] = joint.verify_states(reference, pairs[arm], expected)
    native, paired = pairs['native'], pairs['paired']
    joint.compare_identity(native, paired)
    require(joint.training_argv(plans['native']['sft_arguments']) == joint.training_argv(plans['paired']['sft_arguments']), 'Matched original training argv differs')
    for key in ('gpus', 'cpu_threads', 'worker_threads', 'max_ram_gib', 'max_gpu_memory_mib', 'environment', 'timeout_seconds', 'kind', 'diagnostic_timing', 'decision'):
        require(native['job'][key] == paired['job'][key], 'Matched resource scope differs: ' + key)
    for key in ('boot_id', 'loaded_driver', 'uuids', 'environment', 'cores'):
        require(native['launch'][key] == paired['launch'][key], 'Matched actual environment differs: ' + key)
    require(datetime.fromisoformat(native['receipt']['finished_utc']) <= datetime.fromisoformat(paired['launch']['started_utc'])
        and sum(item['receipt']['wall_seconds'] for item in pairs.values()) <= 180, 'Controlled PairedMul arms overlap or exceed180s')
    loops = [item['result']['measured_loop'] for item in (native, paired)]
    return {'schema': 'e2b_paired_mul_exact_SFT_readout_v1', 'created_utc': datetime.now(timezone.utc).isoformat(),
        'status': 'EXACT_SELECTED_NORM_TRAJECTORY_AND_FULL_STATES_VERIFIED', 'all42_loss_gradient_rows_and6aggregate_losses_exact_both_arms': True,
        'full100adapters_all_rank400Adam100update1_gradient_payloads_bytes_exact_both_arms': True,
        'all_rank_update6_full100_parameter_gradient_digests_exact_both_arms': True, 'update6_gradient_payload_files_retained': False,
        'exact_states': states, 'runtime_witnesses': runtimes,
        'inherited_export_key_scope': 'exact_states ranks final_gradients is the legacy helper key for UPDATE1 payloads; final update6 gradients are full100-parameter preclip hashes plus identical clipping/norm source, not exported arrays',
        'quality_reuse': {'eligible': True, 'native_quality_forward_calls': 0, 'selected_norm_admission_sha256': prespec['selected_norm_admission']['sha256'],
            'primary_pooled66': admission['quality']['populations']['expanded66'], 'fresh22_diagnostic': admission['quality']['populations']['fresh22'],
            'scope': 'Exact retained selected norm final adapter bytes/fullstates; no new quality/population claim'},
        'useful_training_FLOPs_both_arms': 2530043430322176,
        'performance': {'native': loops[0], 'paired': loops[1],
            'throughput_change_pct': 100 * (loops[1]['input_tokens_per_second'] / loops[0]['input_tokens_per_second'] - 1),
            'training_time_change_pct': 100 * (loops[1]['seconds'] / loops[0]['seconds'] - 1),
            'training_energy_change_pct': 100 * (loops[1]['joules'] / loops[0]['joules'] - 1),
            'positive_throughput_gain': loops[1]['seconds'] < loops[0]['seconds'],
            'scope': 'Matched six-update covering loops/six-board NVML energy, zero heldout work'},
        'original_strict_compact_numerical_qualified': False, 'original_compact_old44_quality': 'INCONCLUSIVE_UNCHANGED',
        'automatic_promotion': False, 'hardware_limit_proven': False, 'GPU_calls': 0,
        'evidence_sha256': {str(path): stats.sha(path) for item in pairs.values() for path in
            [item['path'] / name for name in ('job.json', 'launch.json', 'receipt.json', 'worker/result.json')]},
        'limits': ['Exact one-seed six-update trajectory/state only; no convergence/repair/physics closure.',
            'Pair comparison omits quality in both arms; prior norm pilot is an exact-state/quality reference, not a controlled throughput comparator.',
            'First-update gradient arrays and all42 full-gradient hashes remain separate evidence; no retained update6 gradient arrays exist.',
            'Original compact strict failure/old44 uncertainty, fresh22 norm uncertainty, prior profile cost/coverage failures remain.']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true'); parser.add_argument('--plan', type=Path); parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not args.run:
        print(json.dumps({'status': 'prepared_only', 'GPU_calls': 0, 'payload_reads': 0, 'framework_imports': [], 'automatic_promotion': False})); return
    require(args.plan and args.output and not args.output.exists(), 'Declare sealed PairedMul readout and fresh output')
    prespec = stats.read(args.plan)
    require(prespec['dispatch_admitted'] is True and prespec['schema'] == 'e2b_paired_mul_readout_preparation_v1', 'PairedMul CPU readout not admitted')
    require(stats.sha(Path(__file__)) == prespec['reader_sha256'], 'PairedMul reader differs from prespec')
    for path, digest in prespec['source_sha256'].items():
        require(stats.sha(Path(path)) == digest, 'Frozen helper/source differs')
    os.environ['CUDA_VISIBLE_DEVICES'] = ''; os.sched_setaffinity(0, {46, 47})
    began, stop = time.monotonic(), threading.Event()
    def guard():
        while not stop.wait(.1):
            if time.monotonic() - began > 110 or resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024 > 2*1024**3:
                os._exit(86)
    watcher = threading.Thread(target=guard, daemon=True); watcher.start()
    result = analyze(prespec); stop.set(); watcher.join(timeout=1)
    require('torch' not in sys.modules and 'numpy' not in sys.modules, 'Framework entered stdlib reader')
    result['reader_plan_sha256'] = stats.sha(args.plan)
    result['CPU_resources'] = {'affinity': sorted(os.sched_getaffinity(0)), 'wall_seconds': time.monotonic() - began,
        'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024, 'framework_imports': [], 'GPU_calls': 0}
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False); stream.write('\n')
    print(json.dumps({'status': result['status'], 'output': str(args.output), 'CPU_resources': result['CPU_resources']}))


if __name__ == '__main__':
    main()
