"""Reject replay credit, incomplete event evidence and failed native trajectories."""
from copy import deepcopy
from fractions import Fraction

import pytest
from benchmarks.training_perf import small_sft_mixed_readout as readout


def evidence():
    rows = [dict(optimizer_step=i, input_tokens=readout.base.TOKENS[0], adapter_grad_norm=1.,
                 global_loss_contribution=.5, allocator=dict(num_alloc_retries=0, num_ooms=0)) for i in range(2)]
    records = [dict(update=1, useful_flops=10, gpu=0, completed=True, time_bounds_verified=True,
                    stream_join_verified=True, start_ns_min=100, start_ns_max=101,
                    end_ns_min=102, end_ns_max=103, event_handles=[2*i, 2*i+1]) for i in range(38)]
    observer = dict(rank=0, gpu_UUIDs=readout.base.UUIDS, native_measured_updates=1,
                    actual_event_completion_bounds=True, query_thread_stopped=True, capture_disabled=False,
                    run_failed=False, fine_observer_version=3, grouped_scope_size=3, records=records,
                    retained_event_count=76, common_start_ns=100)
    return observer, rows


def test_conserved_original_work_with_complete_events():
    observer, rows = evidence()
    assert readout.validate_records(observer, rows, 0, 380) == 1


@pytest.mark.parametrize('fault', ['extra_replay_credit', 'missing_event', 'recycled_event', 'nonfinite_gradient', 'early_event'])
def test_corrupt_useful_evidence_cannot_qualify(fault):
    observer, rows = evidence()
    if fault == 'extra_replay_credit':observer['records'][0]['useful_flops'] += 1
    elif fault == 'missing_event':observer['records'][0]['event_handles'].pop()
    elif fault == 'recycled_event':observer['records'][0]['event_handles'][0] = 2
    elif fault == 'nonfinite_gradient':rows[1]['adapter_grad_norm'] = float('nan')
    else:observer['records'][0]['start_ns_min'] = 99
    with pytest.raises(ValueError):readout.validate_records(observer, rows, 0, 380)


def test_unconsumed_checkpoint_outputs_cannot_qualify():
    cache = dict(selected_layer_indices=readout.GLOBAL_LAYERS, max_output_bytes=2000*2**20,
                 cached_forward_calls=14, reused_forward_calls=14, cached_output_bytes=0,
                 peak_cached_output_bytes=100, layers={str(i):dict(cached_forward_calls=2, reused_forward_calls=2)
                                                     for i in readout.GLOBAL_LAYERS})
    mlp = dict(saved=70, reused=70, bytes=0, max_bytes=4*2**30, peak_bytes=100)
    readout.validate_cache(dict(attention_cache=cache), mlp, 1)
    bad = deepcopy(cache);bad['reused_forward_calls'] -= 1
    with pytest.raises(ValueError):readout.validate_cache(dict(attention_cache=bad), mlp, 1)
    bad = deepcopy(mlp);bad['bytes'] = 1
    with pytest.raises(ValueError):readout.validate_cache(dict(attention_cache=cache), bad, 1)


@pytest.mark.parametrize('rank,ratio', [(0, Fraction(1, 2)), (2, Fraction(1652, 3303))])
def test_precision_accounting_uses_each_architecture_peak_and_actual_mlp_widths(rank, ratio):
    tokens = 32140
    for first, widths in [(12, [6144]*3), (15, [12288]*3), (33, [12288]*2)]:
        mlp = sum(6*tokens*1536*width for width in widths)
        attention = 100
        row = dict(unit=f'small_original_forward_layers_{first}', useful_flops=mlp+attention)
        equivalent, fp16 = readout.precision_work(row, rank, tokens)
        assert fp16 == mlp and equivalent == attention+mlp*ratio
    row = dict(unit='small_original_mlp_VJP_group_0', useful_flops=100)
    assert readout.precision_work(row, rank, tokens) == (100*ratio, 100)
    row['unit'] = 'small_original_attention_VJP_group_0'
    assert readout.precision_work(row, rank, tokens) == (100, 0)


def test_per_layer_capture_requires_all_107_records_and_214_unique_events():
    observer, rows = evidence()
    observer['grouped_scope_size'] = 1
    observer['records'] = [dict(observer['records'][0], event_handles=[2*i, 2*i+1]) for i in range(107)]
    observer['retained_event_count'] = 214
    assert readout.validate_records(observer, rows, 0, 1070) == 1
    observer['records'].pop()
    with pytest.raises(ValueError):readout.validate_records(observer, rows, 0, 1060)


def test_precision_accounting_does_not_credit_adjacent_layers_in_finer_brackets():
    tokens = 32140
    work = 6*tokens*1536*12288
    row = dict(unit='small_original_forward_layers_15', useful_flops=work+100)
    assert readout.precision_work(row, 0, tokens, group=1) == (Fraction(work, 2)+100, work)
