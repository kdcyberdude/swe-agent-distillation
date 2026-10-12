"""Strict48 count/cache/source-route reader; exact trajectory is diagnostic, quality held."""
import argparse
import ast
from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path
import resource
import sys

HERE = Path(__file__).resolve().parent
PREFIX = 'e2b-astra-gpu-gradient-validation-resume-20261011'
BASE = HERE / 'e2b-astra-25pct-sustained-resume-20261011-reader-v1.py'
BASE_SHA = '1e7170d69351a6cda0253af51ed977d5f6657fa0c35abb7b43230c9081eff36d'
READ_LIMIT = 64 * 2**20


def require(value, message):
    if not value:
        raise ValueError(message)


def derived_verify():
    source = BASE.read_text()
    require(hashlib.sha256(source.encode()).hexdigest() == BASE_SHA, 'Pinned original strict count reader')
    spec = importlib.util.spec_from_file_location('_gradient48_base_count_reader', BASE)
    module = importlib.util.module_from_spec(spec)
    exec(compile(source, str(BASE), 'exec'), module.__dict__)
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == 'verify')
    original = ast.get_source_segment(source, node)
    changed = original
    changes = [
        ("witness['original_SFT_source_forks'] == 0", "witness['original_SFT_source_forks'] == 1"),
        ("plan['sustained_controller']", "plan['gradient_controller']"),
        ("controller['seconds'] <= 920", "controller['seconds'] <= 220"),
        ('15155', '1715'), ('182163126983196672', '20240347442577408'),
        ('19759680', '2195520'), ('336888', '37432'),
        ("loop['updates'] == 432", "loop['updates'] == 48"),
        ('updates=432', 'updates=48'), ('endpoint432_quality_qualification', 'endpoint48_quality_qualification'),
    ]
    for before, after in changes:
        require(before in changed and after not in changed, 'Declared48 count reader seam: ' + before)
        changed = changed.replace(before, after)
    restored = changed
    for before, after in reversed(changes):
        restored = restored.replace(after, before)
    require(restored == original, 'Count-reader whole-source inverse')
    namespace = {**vars(module), 'UPDATES': 48}
    exec(compile(changed, str(__file__) + ':original_count_checks48', 'exec'), namespace)
    return namespace['verify'], dict(base_source_sha256=BASE_SHA, changes=changes,
                                    inverse_source_equal=True, rendered_verify_sha256=hashlib.sha256(changed.encode()).hexdigest())


def verify_route(values, plan, plan_sha):
    expected = dict(kind='ordered_gradient_validation_transfer_batching_v2',
                    exact_namespace='_e2b_pointer_product_sealed_sft', calls=1,
                    original_source_sha256=plan['source_sha256'][plan['sft_worker']],
                    rendered_source_sha256=plan['gradient_validation']['rendered_sft_sha256'],
                    scheduling_candidate_sha256=plan['gradient_validation']['candidate_sha256'],
                    every_update_hash_preserved=True, per_update_finite_checks_preserved=True,
                    norm_reduction_order_and_clip_unchanged=True, update1_exports_preserved=True,
                    whole_source_inverse_equal=True)
    modified_paths = {plan[key] for key in ('sft_worker', 'softmax_entry', 'norm_entry', 'composition_entry')}
    for rank in range(6):
        route = values[f'gradient{rank}']
        require(route['rank'] == rank and route['completed'] and route['loader_hooks_restored']
                and route['plan_sha256'] == plan_sha
                and route['entry_sha256'] == plan['source_sha256'][plan['cache_entry']]
                and route['gradient_validation_scheduling_fork'] == expected
                and route['rendered_pilot_main_sha256'] == plan['gradient_validation']['rendered_pilot_main_sha256'],
                'Actual completed/restored scheduling route witness')
        changed = [v for v in route['loaded'] if v['declared_change'] != 'none']
        require(len(changed) == 4 and {v['path'] for v in changed} == modified_paths, 'Only exact four declared in-memory modules')
        expected_python_route = [(plan[key], name) for key, name in (
            ('softmax_entry', '_e2b_av_cache_selected_softmax'),
            ('norm_entry', '_e2b_softmax_resource_selected_norm'),
            ('norm_kernel', '_e2b_fused_norm_sft_kernel'),
            ('composition_entry', '_e2b_fused_norm_sft_composition'),
            ('compact_wrapper', '_e2b_compact_pointer_compact'),
            ('pointer_wrapper', '_e2b_compact_pointer_pointer'),
            ('sft_worker', '_e2b_pointer_product_sealed_sft'))]
        require([(v['path'], v['namespace']) for v in route['loaded'] if v['path'].endswith('.py')] == expected_python_route,
                'Actual original nested Python load order/namespaces')
        require(Counter((v['path'], v['namespace']) for v in route['loaded'] if not v['path'].endswith('.py'))
                == Counter({(path, name): 2 for name, path in plan['native_libraries'].items()}), 'Both original native extensions loaded by compact and pointer paths')
        for entry in route['loaded']:
            path = entry['path']
            require(entry['original_sha256'] == plan['source_sha256'][path], 'Loaded original source pins')
            if path == plan['sft_worker']:
                require(entry['namespace'] == expected['exact_namespace']
                        and entry['declared_change'] == 'gradient_scheduling_and_source_metadata'
                        and entry['rendered_sha256'] == expected['rendered_source_sha256'], 'Exact final pointer namespace')
            elif path in modified_paths:
                require(entry['declared_change'] == 'source_fork_witness_only'
                        and entry['rendered_sha256'] == plan['gradient_validation']['rendered_wrapper_sha256'][path], 'Only truthful wrapper witness change')
            else:
                require(entry['declared_change'] == 'none' and entry['rendered_sha256'] == entry['original_sha256'], 'Other modules unchanged')
        for role in ('cache', 'softmax', 'norm', 'composition'):
            witness = values[f'{role}{rank}']
            require(witness['rank'] == rank and witness['completed'] is True
                    and witness['original_SFT_source_forks'] == 1
                    and witness['gradient_validation_scheduling_fork'] == expected
                    and witness['plan_sha256'] == plan_sha, 'Truthful nested scheduling fork witness')
        softmax, norm, composition = [values[f'{role}{rank}'] for role in ('softmax', 'norm', 'composition')]
        require(softmax['original_extension_restored'] and softmax['original_selected_norm_delegations'] == 1
                and softmax['backward_arithmetic_native'] and softmax['cached_forward_arithmetic_native']
                and softmax['entry_sha256'] == plan['source_sha256'][plan['softmax_entry']], 'Original softmax restoration/arithmetic/delegation')
        require(norm['original_norm_method_restored'] and norm['original_composition_delegations'] == 1
                and norm['heldout_no_grad_uses_original_norm'] and norm['unscaled512_uses_original_norm']
                and norm['entry_sha256'] == plan['source_sha256'][plan['norm_entry']], 'Original norm restoration/delegation')
        require(composition['original_SFT_delegations'] == 1 and composition['pointer_products_enabled_in_both_arms']
                and composition['compact_backward_enabled']
                and composition['entry_source_sha256'] == plan['source_sha256'][plan['composition_entry']], 'Original compact/pointer delegation')
        for row in values['result']['per_rank'][rank]['rows']:
            digest = row['gradient_sha256']
            require(isinstance(digest, str) and len(digest) == 64 and all(c in '0123456789abcdef' for c in digest), 'Every warmup/productive full-gradient hash present')
    require(values['result']['source_sha256'] == expected['rendered_source_sha256'], 'Result binds actual rendered training code')
    return expected


def compare_rows(reference, result):
    require(len(reference['per_rank']) == len(result['per_rank']) == 6, 'Six matched reference ranks')
    failures, counts = [], {key: 0 for key in ('gradient_sha256', 'global_loss_contribution', 'adapter_grad_norm', 'nonzero_lora_a_gradient_count')}
    for rank, (old, new) in enumerate(zip(reference['per_rank'], result['per_rank'])):
        require(old['rank'] == new['rank'] == rank and len(old['rows']) == len(new['rows']) == 49, 'Original49-row reference')
        for index, (a, b) in enumerate(zip(old['rows'], new['rows'])):
            for key in ('repetition', 'warmup', 'optimizer_step', 'batch_index', 'batch_sha256', 'input_tokens', 'target_tokens', 'global_input_tokens', 'global_target_tokens', 'useful_model_training_flops_estimate'):
                require(a[key] == b[key], 'Matched original reference work/state sequence')
            for key in counts:
                if a[key] != b[key]:
                    counts[key] += 1
                    if len(failures) < 20:
                        failures.append(dict(rank=rank, repetition=index, field=key, reference=a[key], candidate=b[key]))
    return dict(all294_rows_exact=not any(counts.values()), differences_by_field=counts,
                first20_differences=failures, interpretation='Exact-arithmetic scheduling diagnostic; investigate first local divergence if any difference. No quality promotion.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"status":"DEFAULT_OFF","framework_imports":0,"payload_reads":0}')
        return
    require(args.plan is not None and args.plan.resolve() == HERE / (PREFIX + '-reader-admitted-v1.json'), 'Exact reader admission')
    require(args.output is not None and not args.output.exists(), 'Fresh reader result')
    resource.setrlimit(resource.RLIMIT_AS, (512*2**20, 512*2**20))
    resource.setrlimit(resource.RLIMIT_CPU, (120, 120))
    consumed = 0
    def read(path, expected=None):
        nonlocal consumed
        path = Path(path)
        require(path.suffix == '.json', 'Only named compact JSON metadata')
        consumed += path.stat().st_size
        require(consumed <= READ_LIMIT, '64MiB metadata read bound')
        raw = path.read_bytes()
        require(expected is None or hashlib.sha256(raw).hexdigest() == expected, 'Pinned metadata changed')
        return json.loads(raw)
    prep = read(HERE / (PREFIX + '-reader-PREP-v1.json'))
    admission = read(args.plan)
    require(set(admission) == set(prep) and admission['default_off'] is False and admission['dispatch_allowed'] is True, 'Explicit CPU root admission')
    for key, value in prep.items():
        if key not in ('default_off', 'dispatch_allowed', 'metadata_paths', 'metadata_sha256', 'root_source_runtime_gate'):
            require(admission[key] == value, 'Protected reader field')
    require(hashlib.sha256(Path(__file__).read_bytes()).hexdigest() == admission['reader_sha256'], 'Actual reader source pin')
    gate = admission['root_source_runtime_gate']
    review = read(gate['path'], gate['sha256'])
    require(review['actual_closed_source_archive_verified'] is True
            and review['original_all_six_lease_runtime_verified'] is True
            and review['source_changes_only_declared_gradient_scheduling_and_witnesses'] is True,
            'Root archive/runtime/namespace source gate')
    roles = {'receipt', 'result', 'controller', 'operation_plan', 'fixture', 'reference_result'}
    roles.update(f'{kind}{rank}' for kind in ('cache', 'state', 'gradient', 'softmax', 'norm', 'composition') for rank in range(6))
    require(set(admission['metadata_paths']) == roles, 'Complete exact metadata roles')
    require(set(admission['metadata_sha256']) == set(admission['metadata_paths'].values()), 'Every metadata role pinned')
    values = {role: read(path, admission['metadata_sha256'][path]) for role, path in admission['metadata_paths'].items()}
    require(values['receipt']['exit_code'] == 0 and values['receipt']['timed_out'] is False, 'Actual terminal receipt')
    plan_sha = admission['metadata_sha256'][admission['metadata_paths']['operation_plan']]
    plan = values['operation_plan']
    require(admission['metadata_sha256'][admission['metadata_paths']['reference_result']] == plan['gradient_validation']['reference_result']['sha256'], 'Retained current AV48 reference pin')
    route = verify_route(values, plan, plan_sha)
    verify, derivation = derived_verify()
    result = verify(values['result'], [values[f'cache{r}'] for r in range(6)], [values[f'state{r}'] for r in range(6)],
                    values['controller'], plan, values['fixture'], plan_sha)
    comparison = compare_rows(values['reference_result'], values['result'])
    old, new = values['reference_result']['measured_loop'], values['result']['measured_loop']
    memory = [dict(rank=r, peak_reserved_bytes=max(x['peak_reserved_bytes'] for x in values['result']['per_rank'][r]['rows']),
                   delta_from_reference_bytes=max(x['peak_reserved_bytes'] for x in values['result']['per_rank'][r]['rows'])
                   - max(x['peak_reserved_bytes'] for x in values['reference_result']['per_rank'][r]['rows'])) for r in range(6)]
    result.update(status='GRADIENT48_COUNTS_ROUTE_PASS_' + ('EXACT_TRAJECTORY_PASS_ENDPOINT_HELD' if comparison['all294_rows_exact'] else 'EXACT_TRAJECTORY_DIFFERENCE_INVESTIGATE'),
                  trajectory_diagnostic=comparison, gradient_scheduling_route=route, source_derivation=derivation,
                  performance=dict(reference=old, candidate=new, throughput_change_pct=100*(new['input_tokens_per_second']/old['input_tokens_per_second']-1),
                                   time_change_pct=100*(new['seconds']/old['seconds']-1), energy_change_pct=100*(new['joules']/old['joules']-1)),
                  memory=memory, metadata_bytes_read=consumed, source_runtime_gate=gate, quality_reuse_eligible=False,
                  endpoint_payload_finite_pass=False, minimum_time_energy_to_equivalent_quality=None,
                  all_required_count_checks_preserved=True, automatic_promotion=False, goal_complete=False)
    require(not any(name in sys.modules for name in ('torch', 'numpy', 'safetensors', 'transformers')), 'No framework in metadata reader')
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)


if __name__ == '__main__':
    main()
