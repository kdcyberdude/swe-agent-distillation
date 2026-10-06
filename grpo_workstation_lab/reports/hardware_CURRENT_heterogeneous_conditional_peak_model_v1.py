"""CPU-only conditional arithmetic, from sealed token-free operation metadata.

These are clock-envelope/source-path models, not measured traffic, complete-cycle
Tmin, or an absolute speed limit. No torch, model or runtime access is used.
"""
import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
BF16_FIELDS = ('frozen_native_direct_FW_BF16_dot_FLOPs',
    'frozen_dense_input_VJP_BF16_dot_FLOPs', 'LoRA_direct_FW_BF16_dot_FLOPs',
    'LoRA_BW_BF16_dot_FLOPs', 'head_direct_FW_BF16_dot_FLOPs',
    'head_input_VJP_BF16_dot_FLOPs', 'head_checkpoint_replay_BF16_dot_FLOPs')
ATTENTION_FIELDS = ('attention_FW_logical_FP32_rectangle_dot_FLOPs',
    'attention_V8_inner_replay_logical_FP32_rectangle_dot_FLOPs',
    'attention_efficient_BW_nominal_logical_FP32_rectangle_dot_FLOPs')
# PCIe Gen4 x16 encoded directional envelope, before packet/transaction overhead.
PCIE_ENCODED_BYTES_PER_SECOND = 16e9 * 16 * (128 / 130) / 8


def link(path):
    return {'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}


def calculate(counts, inventory):
    cases = counts['per_case_counts']
    gpu = {int(x['index']): x for x in inventory['selected_GPU_rows']}
    if len(cases) != 144 or set(gpu) != set(range(6)):
        raise ValueError('Exact144-case/fixed-six metadata required')
    if any((x['flat_call_index'], x['rank'], x['round']) != (i, i % 6, i // 6)
            for i, x in enumerate(cases)):
        raise ValueError('Original round-robin assignment required')
    rows = []
    for x in cases:
        card = gpu[x['rank']]
        if (card['pcie_gen_current'], card['pcie_width_current']) != ('4', '16'):
            raise ValueError('Saved actual Gen4x16 binding required')
        sm = 170 if '5090' in card['name'] else 128
        frequency = int(card['sm_clock_max_reported_MHz']) * 1e6
        bf16_peak, tf32_peak = sm * 512 * frequency, sm * 256 * frequency
        bf16 = sum(x[key] for key in BF16_FIELDS)
        physical_fw = 2 * x['S'] * counts['topology']['frozen_dense_elements']
        projection_reuse = bf16 - x['frozen_native_direct_FW_BF16_dot_FLOPs'] + physical_fw
        active = x['attention_FW_plus_BW_mathematical_active_edge_dot_FLOPs']
        rectangle = sum(x[key] for key in ATTENTION_FIELDS)
        forward_rectangle = sum(x[key] for key in ATTENTION_FIELDS[:2])
        backward_rectangle = x[ATTENTION_FIELDS[2]]
        h2d = (x['shared_dense_VJP_H2D_ideal_MLP_cache_bytes']
            + x['shared_prepared_FW_H2D_unique_group_minimum_bytes']
            + x['attention_final_gradient_H2D_bytes'])
        d2h = x['attention_KV_gradient_D2H_bytes'] + x['attention_Q_gradient_D2H_bytes']
        row = {'rank': x['rank'], 'round': x['round'], 'physical_index': x['rank'],
            'source_BF16_only_seconds': bf16 / bf16_peak,
            'physical_projection_reuse_BF16_only_seconds': projection_reuse / bf16_peak,
            'active_edge_attention_ideal_FP32_only_seconds': active / tf32_peak,
            'source_BF16_plus_active_edge_FastF32_TC_budget_seconds': bf16 / bf16_peak + 3 * active / tf32_peak,
            'source_BF16_plus_nominal_rectangle_FastF32_TC_budget_seconds': bf16 / bf16_peak + 3 * rectangle / tf32_peak,
            'source_ideal_cache_and_prepared_H2D_link_only_seconds': h2d / PCIE_ENCODED_BYTES_PER_SECOND,
            'explicit_attention_D2H_link_only_seconds': d2h / PCIE_ENCODED_BYTES_PER_SECOND}
        for streams in (1, 4):
            # Four CTAs per original inner BW; at most four simultaneous calls.
            bw_tf32_shape_peak = min(sm, 4 * streams) * 256 * frequency
            row[f'nominal_rectangle_compute_{streams}stream_shape_model_seconds'] = (
                bf16 / bf16_peak + 3 * forward_rectangle / tf32_peak
                + 3 * backward_rectangle / bw_tf32_shape_peak)
        rows.append(row)
    metrics = [k for k in rows[0] if k.endswith('_seconds')]
    rounds = [{'round': j, **{key: max(x[key] for x in rows if x['round'] == j)
        for key in metrics}} for j in range(24)]
    rank_totals = {str(r): {key: sum(x[key] for x in rows if x['rank'] == r)
        for key in metrics} for r in range(6)}
    totals = counts['scheduled_totals']
    h2d = sum(totals[k] for k in ('shared_dense_VJP_H2D_ideal_MLP_cache_bytes',
        'shared_prepared_FW_H2D_unique_group_minimum_bytes', 'attention_final_gradient_H2D_bytes'))
    d2h = totals['attention_KV_gradient_D2H_bytes'] + totals['attention_Q_gradient_D2H_bytes']
    return {'kind': 'hardware_CURRENT_heterogeneous_conditional_peak_bound_CPU_v1',
        'performance_qualification': False, 'GPU_actions': 0, 'model_payload_reads': 0,
        'clock_envelope': 'Per-card firmware-reported maximum SM clock from one saved inventory; conditional unchanged configuration, not sustained or universal',
        'workload': {'scheduled_calls': 144, 'rounds': 24, 'decoder_tokens': totals['S'],
            'scheduled_actions': totals['T'], 'real_actions': 48238},
        'source_direct_BF16_FLOPs': sum(totals[k] for k in BF16_FIELDS),
        'physical_projection_FW_reuse_arithmetic_BF16_FLOPs': sum(totals[k] for k in BF16_FIELDS)
            - totals['frozen_native_direct_FW_BF16_dot_FLOPs']
            + 2 * totals['S'] * counts['topology']['frozen_dense_elements'],
        'per_case_conditional_seconds': rows, 'per_rank_conditional_seconds': rank_totals,
        'per_round_maxima_conditional_seconds': rounds,
        'sum_of_original_round_maxima_conditional_seconds': {key: sum(x[key] for x in rounds) for key in metrics},
        'PCIe_encoded_directional_bytes_per_second_before_payload_overhead': PCIE_ENCODED_BYTES_PER_SECOND,
        'source_policy_traffic_models': {'ideal_MLP_cache_plus_prepared_and_final_attention_H2D_bytes': h2d,
            'explicit_attention_D2H_bytes': d2h, 'aggregate_host_H2D_cut_floor_function': f'{h2d}/beta_host_H2D_bytes_per_second',
            'aggregate_host_D2H_cut_floor_function': f'{d2h}/beta_host_D2H_bytes_per_second',
            'actual_traffic_measured': False, 'activation_offload_and_replays_excluded': True},
        'interpretation': {
            'round_formula': 'sum_j max_r conditional_cost[r,j]; no work reassignment',
            'BF16': 'Source direct/native full-group work and known head replay; unknown decoder/nested checkpoint replays excluded',
            'projection_reuse': 'Algorithmic arithmetic variant removes duplicate frozen full-group FW; not implemented or qualified',
            'active_edge_FP32': 'Logical attention FW+four-gradient-product mathematical work at full-card ideal FP32 rate; not original FastF32 instruction count',
            'TC_budget': 'Three TF32 products per logical FastF32 dot, shared Tensor Core issue budget; ideal rates and serial source projection/attention boundaries',
            'rectangle': 'Submitted rectangle model can differ from actual skip/pad kernel work; conditional estimate rather than universal lower bound',
            'shape_model': 'Confirmed four-CTA deterministic BW assumed;1stream≤4SM versus4streams≤16SM. Full-card roof granted to FW/innerFW; all other costs ignored',
            'traffic': 'Ideal existing storage/cache-policy minima; not algorithmically mandatory after arbitrary caching/layout changes. Copies may overlap compute/full-duplex, do not blindly add',
            'excluded': counts['exclusions']},
        'complete_cycle_Tmin_seconds': None, 'calibrated_CURRENT_target_seconds': None,
        'guaranteed_speedup_or_finish_ETA': None}


if __name__ == '__main__':
    inputs = [HERE / 'gemma_CURRENT_source_operation_counts_v1.json',
        HERE / 'ROOT_hardware_roofline_passive_inventory_v1.json']
    result = calculate(*(json.loads(p.read_text()) for p in inputs))
    result['inputs'] = [link(p) for p in inputs]
    result['estimator'] = link(Path(__file__).resolve())
    print(json.dumps(result, indent=2, sort_keys=True))
