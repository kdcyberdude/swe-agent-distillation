"""Default-off exact-state and controlled-loop readout of one extra SAC cache pair."""
import argparse
import ast
import copy
from datetime import datetime
import inspect
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time

import e2b_paired_mul_sft_readout_resume_20261008 as inherited

exact, norm, joint, stats, quality = inherited.exact, inherited.norm, inherited.joint, inherited.stats, inherited.quality
HERE, ROOT, require = inherited.HERE, inherited.ROOT, inherited.require
ENTRY = str(HERE / 'e2b_single_mlp_cache_sft_resume_20261008.py')


def pin(link):
    return quality.pinned(link['path'], link['sha256'])


def cache_contract(item, arm, plan, digest):
    config, _ = joint.archived(item, str(ROOT / 'models/gemma-4-E2B-it/config.json'))
    text = config['text_config']
    require(text['hidden_size'] == 1536 and len(text['layer_types']) == 35, 'Original cache geometry differs')
    for rank, report in enumerate(item['result']['per_rank']):
        changed = arm == 'extra1' and rank in (2, 3, 4)
        metadata = report['checkpoint_cache']
        projections = {str(i): ['gate_proj', 'up_proj', 'down_proj'] if rank in (0, 1, 5)
            or i < 15 or i % 2 == 0 or changed and i in (15,) else ['down_proj'] for i in range(35)}
        require(metadata['mode'] == 'mlp_window_capacity' and metadata['layer_indices'] == list(range(35))
            and metadata['projections'] == projections and (metadata['device_capacity_bytes'] > 28 * 2**30) == (rank in (0, 1, 5)),
            'Original native capacity or declared two-pointer route differs')
        total = {name: 0 for name in ('saved_calls', 'reused_calls', 'saved_output_bytes', 'avoided_matrix_flops')}
        for row in report['rows']:
            tokens = row['input_tokens']; count = sum(map(len, projections.values()))
            widths = [(6144 if i < 15 else 12288) if name != 'down_proj' else 1536
                for i, names in enumerate(projections.values()) for name in names]
            # Every selected frozen projection is saved and replayed once per pass.
            flops = sum(2 * tokens * 1536 * (6144 if i < 15 else 12288)
                for i, names in enumerate(projections.values()) for name in names)
            expected = dict(saved_calls=count, reused_calls=count, saved_output_bytes=2 * tokens * sum(widths), avoided_matrix_flops=flops)
            require(row['checkpoint_cache_observation'] == expected, 'Save/replay count, bytes or avoided GEMM work differs')
            for name, value in expected.items(): total[name] += value
        require(metadata['counts'] == total, 'Whole original seven-pass cache counters differ')
        witness = stats.read(item['path'] / f'worker/single-mlp-cache-runtime-rank{rank}.json')
        require(witness == dict(schema='e2b_single_mlp_cache_runtime_v1', rank=rank, completed=True,
            cache_arm=arm, plan_sha256=digest, entry_sha256=plan['source_sha256'][ENTRY], original_SFT_source_forks=0,
            automatic_promotion=False, configure_calls=1, capacity_bytes=metadata['device_capacity_bytes'],
            added_projection_count=2 if changed else 0, added_layers=[15] if changed else [],
            original_context_factory_reused=True, original_configure_restored=True), 'Cache source/install/cleanup witness differs')


def selected_runtime(item, plan, digest, rows, layers):
    # Reuse the previously verified complete selected Norm/compact/pointer guards.
    # Only the extra candidate witness is checked separately by cache_contract.
    body = ast.parse(inspect.getsource(inherited.admit)).body[0].body
    start = next(i for i, node in enumerate(body) if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == 'runtime' for target in node.targets))
    tail = copy.deepcopy(body[start:])
    require(isinstance(tail[1], ast.Expr) and isinstance(tail[1].value, ast.Call)
        and isinstance(tail[1].value.func, ast.Name) and tail[1].value.func.id == 'mul_witnesses', 'Frozen selected runtime seam changed')
    tail.pop(1)
    tail[0].value.generators[0].iter.elts.pop(0)
    tail[-1] = ast.Return(value=ast.Name(id='runtime', ctx=ast.Load()))
    fn = ast.FunctionDef(name='selected', args=ast.arguments(posonlyargs=[], args=[ast.arg(arg=n)
        for n in ('item', 'plan', 'digest', 'rows', 'layers', 'original')], kwonlyargs=[], kw_defaults=[], defaults=[]),
        body=tail, decorator_list=[])
    namespace = dict(vars(inherited)); exec(compile(ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[])), 'reused-selected-runtime', 'exec'), namespace)
    return namespace['selected'](item, plan, digest, rows, layers, joint.original_arguments(item, plan))


def admit(item, arm, prespec):
    joint.validate_receipt(item)
    require(str(item['path']) == prespec['jobs'][arm], 'Wrong prospective cache job')
    manifest = pin(prespec['manifests'][arm])
    require(all(item['job'][k] == v for k, v in manifest.items()), 'Actual cache manifest differs')
    for digest in set(item['job']['source_sha256'].values()):
        require(stats.sha(item['path'] / 'sources' / digest) == digest, 'Executed source archive changed')
    plan_path = prespec['admitted_plans'][arm]
    require(item['job']['command'] == [str(ROOT / 'benchmarks/.venv/bin/torchrun'), '--standalone', '--nproc-per-node=6', '--',
        ENTRY, '--run', '--plan', plan_path, '--cache-arm', arm, '--output', '{output}'], 'Cache launcher differs')
    plan, digest = joint.archived(item, plan_path)
    prep = pin(prespec['preparations'][arm])
    require(digest == prespec['admitted_plan_sha256'][arm] and plan['dispatch_admitted'] is True
        and plan['default_off'] is False and plan['hold_reason'] is None, 'Cache pilot lacks root admission')
    for key, value in prep.items():
        if key not in ('dispatch_admitted', 'default_off', 'hold_reason', 'source_sha256'):
            require(plan[key] == value, 'Frozen cache contract differs: ' + key)
    require(set(plan) - set(prep) == {'root_source_admission', 'hold_reason'}
        and plan['root_source_admission'] == prespec['root_source_admission'], 'Unexpected root admission fields')
    review, review_digest = joint.archived(item, plan['root_source_admission']['path'])
    require(review_digest == plan['root_source_admission']['sha256'] and review['status'] == 'SOURCE_ADMITTED_BOUNDED_EXACT_CACHE_PILOT',
        'Root cache review changed')
    for path, sha in prep['source_sha256'].items(): require(plan['source_sha256'][path] == sha, 'Frozen cache source changed')
    require(item['job']['source_sha256'] == dict(plan['source_sha256'], **{plan_path: digest}), 'Executed cache closure differs')
    for key, value in prep['resources'].items(): require(item['job'][key] == value, 'Original cache resource cap differs')
    require(item['job']['kind'] == 'performance' and item['job']['environment'] == {} and item['quality'] is None
        and 'heldout_quality' not in item['result'] and plan['cache_arm'] == arm and plan['norm_arm'] == 'fused'
        and item['launch']['uuids'] == plan['uuids'], 'Original selected workload or zero-heldout scope differs')
    expected, rows, layers = joint.verify_training(item, plan)
    require('--quality-inputs' not in plan['sft_arguments'], 'Do not repeat heldout work for exact caching')
    runtime = selected_runtime(item, plan, digest, rows, layers)
    cache_contract(item, arm, plan, digest)
    return plan, expected, runtime


def analyze(prespec):
    admission = pin(prespec['selected_norm_admission'])
    require(admission['norm_training_quality_pilot_supported'] is True and admission['automatic_promotion'] is False,
        'Original selected Norm qualification differs')
    reference = stats.load_job(Path(prespec['reference_job']))
    for name in ('job.json', 'launch.json', 'receipt.json', 'worker/result.json'):
        path = reference['path'] / name
        require(stats.sha(path) == admission['evidence_sha256'][str(path)], 'Norm reference evidence changed')
    pairs, plans, states = {}, {}, {}
    for arm in ('native', 'extra1'):
        pairs[arm] = stats.load_job(Path(prespec['jobs'][arm]))
        plans[arm], expected, _ = admit(pairs[arm], arm, prespec)
        exact.exact_trajectory(reference, pairs[arm], 'native')
        states[arm] = joint.verify_states(reference, pairs[arm], expected)
    a, b = pairs['native'], pairs['extra1']; joint.compare_identity(a, b)
    require(joint.training_argv(plans['native']['sft_arguments']) == joint.training_argv(plans['extra1']['sft_arguments']), 'Matched training argv differs')
    for key in ('gpus', 'cpu_threads', 'worker_threads', 'max_ram_gib', 'max_gpu_memory_mib', 'environment', 'timeout_seconds', 'kind', 'diagnostic_timing', 'decision'):
        require(a['job'][key] == b['job'][key], 'Matched cache resources differ: ' + key)
    for key in ('boot_id', 'loaded_driver', 'uuids', 'environment', 'cores'):
        require(a['launch'][key] == b['launch'][key], 'Matched cache environment differs: ' + key)
    require(datetime.fromisoformat(a['receipt']['finished_utc']) <= datetime.fromisoformat(b['launch']['started_utc'])
        and sum(x['receipt']['wall_seconds'] for x in pairs.values()) <= 180, 'Cache controls overlap or exceed180s')
    loops = [x['result']['measured_loop'] for x in (a, b)]
    return dict(schema='e2b_single_mlp_cache_exact_SFT_readout_v1', status='EXACT_SELECTED_NORM_TRAJECTORY_AND_FULL_STATES_VERIFIED',
        all42_loss_and_full100_gradient_hash_rows_exact=True, all100_adapters_allrank400_Adam6_and_update1_gradient_arrays_exact=True,
        exact_states=states, cache_routes_counts_bytes_work_verified=True, useful_training_FLOPs_both_arms=2530043430322176,
        quality_reuse=dict(eligible=True, new_heldout_calls=0, scope='Exact selected Norm6 state only; Norm48 quality does not become cache48 qualification.'),
        performance=dict(native=loops[0], extra1=loops[1], throughput_change_pct=100*(loops[1]['input_tokens_per_second']/loops[0]['input_tokens_per_second']-1),
            time_change_pct=100*(loops[1]['seconds']/loops[0]['seconds']-1), energy_change_pct=100*(loops[1]['joules']/loops[0]['joules']-1)),
        automatic_promotion=False, physical_limit_proven=False, original_strict_compact_numerical_qualified=False,
        final_update6_gradient_arrays_retained=False, wholecycle_GRPO_qualified=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true'); parser.add_argument('--plan', type=Path); parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not args.run: print(json.dumps(dict(dispatch_allowed=False, GPU_calls=0))); return
    require(args.plan and args.output and not args.output.exists(), 'Root admitted prespec and fresh result required')
    plan = stats.read(args.plan)
    require(plan['dispatch_admitted'] is True and plan['reader_sha256'] == stats.sha(Path(__file__)), 'Reader not admitted')
    for path, digest in plan['source_sha256'].items(): require(stats.sha(Path(path)) == digest, 'Frozen reader source changed')
    os.environ['CUDA_VISIBLE_DEVICES'] = ''; os.sched_setaffinity(0, {36, 37})
    began = time.monotonic(); signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('CPU120s'))); signal.alarm(120)
    result = analyze(plan)
    require('torch' not in sys.modules and 'numpy' not in sys.modules, 'GPU framework entered CPU reader')
    result['CPU_resources'] = dict(seconds=time.monotonic()-began, peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024, GPU_calls=0)
    require(result['CPU_resources']['peak_RSS_bytes'] <= 2 * 2**30, 'CPU2GiB cap exceeded')
    result['readout_plan_sha256'] = stats.sha(args.plan)
    with args.output.open('x') as stream: json.dump(result, stream, indent=2, allow_nan=False); stream.write('\n')
    signal.alarm(0); print(json.dumps(dict(status=result['status'], performance=result['performance'])))


if __name__ == '__main__': main()
