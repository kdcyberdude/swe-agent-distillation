"""Exact action leaves; retain unmatched parent-call timing as unassigned scope."""
import math
from pathlib import Path
from types import FunctionType

import grpo31_ACTING_observer_profile_CPU_stage_analysis_resume_20261009 as prior

if prior.sha(prior.__file__) != 'f21245199604ccda02bf55564c625bdf4e98274f22994f4a15f8a0d7febb8e1f':
    raise ValueError('Frozen failed descriptive analysis v1 changed')

HERE, ROOT = prior.HERE, prior.ROOT
PREFIX = prior.PREFIX
PREP = HERE/(PREFIX+'ready-preparation-v2.json')
ACTUAL = HERE/(PREFIX+'admitted-plan-v2.json')
OUTPUT = HERE/(PREFIX+'result-v2.json')


def analyze_timing(timing, n, elapsed):
    require = prior.require
    require(timing['mode'] == 'wall' and timing['GPU_synchronizations_added'] == 0
        and timing['native_CURRENT_function_bytecode_unchanged'] is True
        and timing['nested_stage_times_not_additive'] is True
        and timing['copy_wall_includes_prior_GPU_readiness'] is True,
        'Original descriptive wall timing contract')
    require(math.isfinite(elapsed) and elapsed > 0, 'Finite actual HTTP duration')
    counts = {prior.COPY: 2*n, prior.HEAD: n, prior.HASH: 2*n, prior.FILE_HASH: 2*n,
        prior.RAW: n, prior.COMMIT: n, prior.WORKER: n}
    parents = {prior.SAMPLER, prior.OBSERVE}
    require(set(timing['stages']) == set(counts)|parents, 'Exact original timed function coverage')
    leaves, unassigned = {}, {}
    for name, row in timing['stages'].items():
        require(type(row['count']) is int and row['count'] > 0 and row['exceptions'] == 0
            and all(type(row[key]) is int and row[key] >= 0 for key in ('sum_ns', 'min_ns', 'max_ns'))
            and row['min_ns'] <= row['max_ns'] and row['sum_ns'] >= row['count']*row['min_ns']
            and row['sum_ns'] <= row['count']*row['max_ns'], 'Exact finite timed row: '+name)
        if name in counts:
            require(row['count'] == counts[name], 'Exact original action-leaf coverage: '+name)
            leaves[name] = dict(count=row['count'], seconds=row['sum_ns']/1e9,
                mean_per_call_ms=row['sum_ns']/row['count']/1e6,
                min_per_call_ms=row['min_ns']/1e6, max_per_call_ms=row['max_ns']/1e6)
        else:
            unassigned[name] = dict(count=row['count'], seconds=row['sum_ns']/1e9,
                minimum_call_ms=row['min_ns']/1e6, maximum_call_ms=row['max_ns']/1e6,
                committed_action_count=n, extra_call_count_diagnostic=row['count']-n,
                action_or_partial_prefill_per_call_identity_retained=False,
                parent_scope_used_for_subtraction_ratio_or_candidate_gain=False)
    sums = {name: timing['stages'][name]['sum_ns'] for name in counts}
    writes = sum(sums[name] for name in (prior.RAW, prior.COMMIT, prior.WORKER))/1e9
    return dict(schema='ACTING_exact_action_leaf_descriptive_analysis_v2', actual_HTTP_seconds=elapsed,
        committed_tokens=n, exact_action_leaf_stages=leaves, unassigned_parent_call_totals=unassigned,
        component_ranking=sorted(counts, key=lambda key: sums[key], reverse=True),
        three_distinct_action_write_stage_seconds=writes,
        one_identical_full_row_SHA_reuse_max_saving_seconds=sums[prior.HASH]/2/1e9,
        FP32_head_scalar_sync_candidate_total_stage_upper_bound_seconds=sums[prior.HEAD]/1e9,
        FP32_head_scalar_sync_candidate_saving_unknown=True,
        source_scope='Overlay excludes unregistered warmup, but registered partial-prefill calls enter both parent timers without action leaves; aggregate metadata cannot locate the extra calls individually.',
        source_consistent_prefill_context='Frozen max-num-batched-tokens1024 and prompt2626 permit two partial-prefill/no-action calls; not an independent per-call attribution.',
        measured_copy_wall_is_physical_transfer_time=False, nested_totals_summed=False,
        parent_totals_divided_by_HTTP_wall_or_action_count=False,
        null_CPU_timer_calibration_used_as_GPU_overhead=False,
        next_measured_decision='Screen one durable authoritative complete-action journal commit on retained records before a fresh matched fixed ACTING GPU call; preserve original controls and qualify the changed durability contract explicitly.',
        statistical_performance_or_hardware_limit_qualification=False)


def main():
    scope = dict(prior.__dict__, analyze_timing=analyze_timing)
    assess = FunctionType(prior.assess.__code__, scope, prior.assess.__name__, prior.assess.__defaults__, prior.assess.__closure__)
    namespace = dict(prior.original.__dict__, __file__=str(Path(__file__).resolve()), PREP=PREP, ACTUAL=ACTUAL, assess=assess)
    for name in ('admission', 'main'):
        function = prior.original.__dict__[name]
        namespace[name] = FunctionType(function.__code__, namespace, function.__name__, function.__defaults__, function.__closure__)
    namespace['main']()


if __name__ == '__main__': main()
