"""Held native410/grouped attention accumulation diagnostic; small CPU readout."""
import argparse
import importlib.util
import inspect
import math
from contextlib import contextmanager
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREFIX = 'sft31-current-attention8-GPU-accum-resume-20261009-'
ENTRY = Path(__file__).resolve()
PREP = HERE / (PREFIX + 'training-binding-preparation-v1.json')
AP = HERE / (PREFIX + 'training-binding-admitted-plan-v1.json')
BASE = HERE / 'sft31-current-grouped-training-binding-resume-20261009-worker-v2.py'
CANDIDATE = HERE / (PREFIX + 'candidate-v1.py')
ENDPOINTS = {'control': 2, 'candidate': 2}
ACTIVE = {}


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


base = load(BASE, 'qualified_grouped_native410_source')
original, ROOT = base.original, base.ROOT
require, read, sha, write, routed = base.require, base.read, base.sha, base.write, base.routed
HELPER, BINDING = base.HELPER, base.BINDING


def small_read(path):
    require(Path(path).stat().st_size <= 2 * 2**20, 'Small result/receipt only')
    return read(path)


def operation_readout(operation_path, receipt_path):
    """No tensors/references read; verify the existing operation's declared gates."""
    result, receipt = small_read(operation_path), small_read(receipt_path)
    rows, failures = [], []
    cases = result.get('cases', [])
    if len(cases) != 2 or {c.get('kind') for c in cases} != {'local', 'global'}:
        failures.append('missing_complete_local_global_operation')
    comparisons = ('native_repeat', 'candidate_repeat', 'paired', 'native_reference',
                   'candidate_reference', 'capture_native')
    for case in cases:
        metrics = case.get('metrics', {})
        if set(metrics) != {'Y', 'gQ', 'gK', 'gV'}:
            failures.append(case.get('kind', 'unknown') + ':missing_component')
        for component, values in metrics.items():
            for comparison in comparisons:
                metric = values.get(comparison, {})
                absolute = comparison in ('native_reference', 'candidate_reference')
                numeric = [metric.get(k) for k in ('relative_L2', 'max_abs', 'coordinate_failures',
                                                  'row_failures', 'exact_zero_row_failures')]
                valid = all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in numeric)
                valid = valid and metric.get('passed') is True and metric.get('finite') is True
                if valid:
                    valid = (metric['relative_L2'] <= (0.005 if absolute else 1e-6)
                             and metric['coordinate_failures'] == 0
                             and metric['exact_zero_row_failures'] == 0
                             and (not absolute or metric['row_failures'] == 0))
                if not valid:
                    failures.append(f"{case.get('kind')}:{component}:{comparison}")
                rows.append(dict(kind=case.get('kind'), component=component, comparison=comparison,
                                 metric=metric, declared_gate_pass=valid))
    closed = receipt.get('exit_code') == 0
    cleanup = (result.get('owned_allocator_cleanup_pass') is True
               and type(result.get('initial_allocator_bytes')) is int
               and result.get('final_allocator_bytes') == result['initial_allocator_bytes'])
    numeric = (not failures and result.get('numerical_qualified') is True
               and all(c.get('passed') is True for c in cases))
    eligible = (closed and cleanup and numeric and not result.get('error')
                and result.get('status') == 'OPERATION_NUMERICAL_SCREEN_PASS_QUALITY_TRAINING_HELD')
    return dict(schema='native_v8_GPU_accum_closed_operation_small_readout_v1',
                operation=dict(path=str(Path(operation_path).resolve()), sha256=sha(operation_path)),
                outer_receipt=dict(path=str(Path(receipt_path).resolve()), sha256=sha(receipt_path)),
                closed_C0=closed, strict_allocator_cleanup_pass=cleanup,
                existing_declared_numerical_gate_pass=numeric,
                primary_error=result.get('error'), source_status=result.get('status'), failures=failures,
                rows=rows, eligible_for_two_update_diagnostic=eligible,
                training_quality_qualified=False, performance_promotion=False,
                limits='Metadata only; actual root source/lease/capture provenance review still required. '
                       'Single SM120 operation does not establish every rank/shape, pilot quality or performance.')


def pinned_record(ref, label):
    require(sha(ref['path']) == ref['sha256'], label + ' pin')
    return small_read(ref['path'])


def admission(path):
    require(Path(path).resolve() == AP, 'Exact held native410 attention plan')
    prep, plan = read(PREP), read(path)
    require(set(plan) == set(prep) | {'root_source_admission'}
            and prep['default_off'] is True and prep['dispatch_allowed'] is False
            and plan['default_off'] is False and plan['dispatch_allowed'] is True,
            'Explicit primary admission')
    require(all(plan[k] == v for k, v in prep.items() if k not in
                ('default_off', 'dispatch_allowed', 'source_sha256', 'hold_reason')),
            'Protected qualified native410 workload and diagnostic budget')
    root = plan['root_source_admission']
    pinned_record(root, 'Independent source/provenance review')
    refs = [root[k] for k in ('operation_prerequisite', 'operation_outer_receipt',
                             'operation_closed_review')]
    require(plan['source_sha256'] == {**prep['source_sha256'], str(PREP): sha(PREP),
            root['path']: root['sha256'], **{r['path']: r['sha256'] for r in refs}},
            'Exact source plus actual operation closure')
    for name, digest in plan['source_sha256'].items():
        require(sha(name) == digest, 'Frozen native410 source changed: ' + name)
    qualified = pinned_record(plan['current_qualified_control'], 'Current grouped best')
    require(qualified['performance_qualified'] is True and qualified['training_quality_qualified'] is True
            and qualified['initializer_exact_state_proof_reused']['all_six_state_and_aliases_exact'] is True
            and qualified['initializer_exact_state_proof_reused']['managed_frozen_projections'] == 410,
            'Qualified arithmetic-preserving native410 control')
    gate = operation_readout(refs[0]['path'], refs[1]['path'])
    closed_review = pinned_record(refs[2], 'Actual operation provenance review')
    require(closed_review['source_and_lease_provenance_pass'] is True
            and closed_review['qualified_control_capture_provenance_pass'] is True
            and closed_review['no_numerical_policy_change'] is True
            and gate['eligible_for_two_update_diagnostic'], 'Actual operation qualification before training')
    require(plan['endpoint_updates'] == ENDPOINTS and plan['phase'] == 'two_update_diagnostic'
            and plan['worker_arguments_by_arm']['control'] == plan['worker_arguments_by_arm']['candidate']
            and plan['raw_owner_enabled'] is False and plan['grouped_forward_reuse_both_arms'] is True,
            'Exactly two original updates; qualified grouped native ownership in both arms')
    return plan


@contextmanager
def layout_context(native, output, rank, mode):
    require(not ACTIVE, 'One native410 attention diagnostic context')
    source = routed(inspect.getsource(base.layout_context), (
        ("binding.training_binding(native,mode=='candidate')", 'binding.training_binding(native,True)'),))
    scope = {**vars(base), **globals()}
    exec(compile(source, str(ENTRY) + ':qualified_grouping_both_arms', 'exec'), scope)
    ACTIVE.update(mode=mode, output=output, rank=rank, group_scope=scope, registry=None,
                  original_attention=None, installed=False, completed=False)
    try:
        with scope['layout_context'](native, output, rank, mode):
            yield
        ACTIVE['completed'] = True
    finally:
        try:
            registry, previous = ACTIVE.get('registry'), ACTIVE.get('original_attention')
            if registry is not None:
                registry.register(ACTIVE['attention_name'], previous)
                require(registry.get_interface(ACTIVE['attention_name'], None) is previous,
                        'Original attention registry restored')
            write(output / f'attention-GPU-accum-binding-rank{rank}.json', {
                'rank': rank, 'mode': mode, 'completed': ACTIVE.get('completed', False),
                'candidate_installed': ACTIVE.get('installed', False), 'original_attention_restored': registry is not None,
                'native_frozen_owners_required': 410, 'LoRA_objects_required': 220,
                'raw_owner_enabled': False, 'grouped_forward_reuse_both_arms': True,
                'candidate_sha256': sha(CANDIDATE), 'plan_sha256': sha(AP),
                'numerical_qualified': False, 'training_quality_qualified': False, 'performance_promotion': False})
        finally:
            ACTIVE.clear()


def install_grouped_policy(policy):
    require(ACTIVE and ACTIVE['group_scope'].get('_ACTIVE_INSTALL') is not None,
            'Public installer resolves in actual nested outer namespace')
    ACTIVE['group_scope']['_ACTIVE_INSTALL'](policy)
    projections = [m for m in policy.modules() if hasattr(m, '_actor_native_marlin_spec')]
    require(len(projections) == 410 and all(m.weight is not None and not m.weight.requires_grad for m in projections)
            and sum(p.requires_grad for p in policy.parameters()) == 220,
            'No raw ownership: original410 frozen weights and220 trainables before original initializer')
    import gemma_tiled_efficient_training_v8 as native
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    previous = ALL_ATTENTION_FUNCTIONS.get_interface(native.NAME, None)
    require(previous is native.tiled_attention_forward, 'Original factory native-v8 selector before swap')
    ACTIVE.update(registry=ALL_ATTENTION_FUNCTIONS, original_attention=previous, attention_name=native.NAME)
    if ACTIVE['mode'] == 'candidate':
        candidate = load(CANDIDATE, 'held_native410_GPU_attention_accumulation')
        ALL_ATTENTION_FUNCTIONS.register(native.NAME, candidate.tiled_attention_forward)
        require(ALL_ATTENTION_FUNCTIONS.get_interface(native.NAME, None) is candidate.tiled_attention_forward,
                'Exact pinned accumulation-only candidate function')
        ACTIVE['installed'] = True


def route_main_source(source):
    return routed(base.route_main_source(source), (
        ("TimeoutError('Declared600s current layout pair rank')", "TimeoutError('Declared300s two-update attention diagnostic')"),
        ('    signal.alarm(600)\n', '    signal.alarm(300)\n')))


def queued_leases(output, plan, plan_path, mode):
    scope = {**vars(original), **globals()}
    exec(compile(inspect.getsource(original.queued_leases), str(ENTRY) + ':original_ancestor_leases', 'exec'), scope)
    return scope['queued_leases'](output, plan, plan_path, mode)


def run(mode, output):
    source = inspect.getsource(original.run)
    changed = routed(source, (
        ("        require(mode=='candidate','Row-only constructor is candidate-only')",
         "        require(mode in ('control','candidate'),'Same qualified native initializer in both arms')"),
        ('    source=route_main_source(inspect.getsource(prior.main));tree=ast.parse(source)',
         '    globals_.update(_layout_reuse_context=layout_context,_install_grouped_policy=install_grouped_policy)\n'
         '    source=route_main_source(inspect.getsource(prior.main));tree=ast.parse(source)'),
        ('        policy,mesh=selected.init_policy(policy,base)',
         '        install_grouped_policy(policy)\n        policy,mesh=selected.init_policy(policy,base)'),
        ("'ENDPOINTS':{'control':6,'candidate':6}", "'ENDPOINTS':{'control':2,'candidate':2}")))
    scope = {**vars(original), **globals(), 'initializer_only_source': original.initializer_only_source}
    exec(compile(changed, str(ENTRY) + ':native410_two_update_outer', 'exec'), scope)
    scope['run'](mode, output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', action='store_true'); parser.add_argument('--plan', type=Path)
    parser.add_argument('--mode', choices=tuple(ENDPOINTS)); parser.add_argument('--output', type=Path)
    parser.add_argument('--read-operation', type=Path); parser.add_argument('--outer-receipt', type=Path)
    args = parser.parse_args()
    if args.read_operation:
        require(not args.run and args.outer_receipt and args.output, 'Bounded CPU metadata readout only')
        write(args.output, operation_readout(args.read_operation, args.outer_receipt))
        return
    if not args.run:
        print('{"default_off":true,"framework_imports":0,"GPU_calls":0}')
        return
    require(args.plan == AP and args.mode and args.output, 'Exact held native410 diagnostic')
    run(args.mode, args.output)


if __name__ == '__main__':
    main()
