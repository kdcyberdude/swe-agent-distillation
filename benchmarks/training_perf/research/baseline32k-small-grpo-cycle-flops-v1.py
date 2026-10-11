"""CPU-only useful inference work from already validated committed metadata.

Call request_report with an original, terminal-validated witness already in RAM.
This module neither reads density payloads nor instruments or launches an actor.
Counts useful matrix geometry, not hardware instructions or kernel padding.
"""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / 'models/gemma-4-E2B-it/config.json'
CONFIG_SHA = '1b28f3d2c3100f6c594754b81107428bd7b822a7f48272ca681dae9d2ec38330'
RUNNER = ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/vllm/v1/worker/gpu_model_runner.py'
RUNNER_SHA = '87c29d08c0bbf66993d8b984811e7325e35e6436242a773feb55ec88f16b2c51'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def pair_prefix(end, window=None):
    """Sum allowed causal keys for query positions [0,end)."""
    bound = end if window is None else min(end, window)
    return bound * (bound + 1) // 2 + (end - bound) * bound


def shape_report():
    raw = CONFIG.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == CONFIG_SHA, 'Pinned small-model config differs')
    config = json.loads(raw)['text_config']
    h, n, heads, kv = (config[k] for k in ('hidden_size', 'num_hidden_layers',
                                          'num_attention_heads', 'num_key_value_heads'))
    require((h, n, heads, kv) == (1536, 35, 8, 1)
            and config['num_kv_shared_layers'] == 20
            and not config['attention_k_eq_v'] and not config['enable_moe_block']
            and config['use_double_wide_mlp'], 'Original dense E2B geometry required')
    ple, first_shared = config['hidden_size_per_layer_input'], n - config['num_kv_shared_layers']
    layers = []
    for index, kind in enumerate(config['layer_types']):
        local, shared = kind == 'sliding_attention', index >= first_shared
        dim = config['head_dim'] if local else config['global_head_dim']
        q, v = heads * dim, kv * dim
        intermediate = config['intermediate_size'] * (2 if shared else 1)
        layers.append(dict(index=index, kind=kind, head_dim=dim, shared_KV=shared,
            base_projection_flops_per_query=2 * h * (2 * q + (0 if shared else 2 * v)),
            MLP_flops_per_query=6 * h * intermediate,
            PLE_layer_flops_per_query=4 * h * ple,
            LoRA_flops_per_query=2 * 32 * (h + q) + (0 if shared else 2 * 32 * (h + v)),
            attention_flops_per_allowed_pair=4 * heads * dim))
    return dict(config_sha256=CONFIG_SHA, layers=layers, window=config['sliding_window'],
        PLE_input_projection_flops_per_query=2 * h * n * ple,
        body_linear_flops_per_query=2 * h * n * ple + sum(
            row[k] for row in layers for k in ('base_projection_flops_per_query',
                'MLP_flops_per_query', 'PLE_layer_flops_per_query', 'LoRA_flops_per_query')),
        full_vocabulary_head_flops_per_row=2 * config['vocab_size'] * h,
        LoRA_projection_count=50, LoRA_rank=32)


def body_work(shapes, start, end):
    require(type(start) is int and type(end) is int and 0 <= start < end <= 32768,
            'Original query position interval required')
    attention = sum(row['attention_flops_per_allowed_pair'] * (
        pair_prefix(end, shapes['window'] if row['kind'] == 'sliding_attention' else None)
        - pair_prefix(start, shapes['window'] if row['kind'] == 'sliding_attention' else None))
        for row in shapes['layers'])
    return (end - start) * shapes['body_linear_flops_per_query'] + attention


def request_report(witness, prompt_tokens, *, fast_prefill_enabled):
    """No qualification substitute: caller first validates actual density/terminal.

    Requires explicit false route evidence: committed positions alone do not
    identify cross-decoder row selection when KV-sharing fast prefill is enabled.
    """
    require(fast_prefill_enabled is False, 'Fast-prefill route needs selected-row metadata')
    shapes = shape_report()
    valid, discarded = witness['steps'], witness['discarded_prefill_steps']
    require(type(prompt_tokens) is int and 0 < prompt_tokens
            and 0 < len(valid) <= 512 and len(discarded) <= 32
            and prompt_tokens + len(valid) <= 32768
            and type(witness['all_sampled_calls_recorded']) is int
            and witness['all_sampled_calls_recorded'] == len(valid) + len(discarded),
            'Complete combined-cap request metadata required')
    records = sorted(valid + discarded, key=lambda step: step['sampler_call_index'])
    require([step['sampler_call_index'] for step in records] == list(range(len(records))),
            'Missing/repeated sampler calls')
    calls, intervals, actions = [], [], 0
    for index, step in enumerate(records):
        row = step['commit_observation']
        start, end, tokens = (row[k] for k in (
            'num_computed_tokens', 'optimistic_seq_len', 'request_num_tokens'))
        require(all(type(value) is int for value in (start, end, tokens))
                and 0 <= start < end <= tokens == prompt_tokens + actions
                and row['discard'] is (end < tokens)
                and row['row_index'] == 0 and row['worker_pid'] == witness['worker_pid']
                and row['request_id'] == witness['internal_engine_request_id']
                and row['source'] == str(RUNNER) and row['source_sha256'] == RUNNER_SHA
                and step['passed'] is True
                and step['action_index'] == (None if row['discard'] else actions),
                'Bound actual committed row/source/action progression required')
        calls.append(dict(sampler_call_index=index, query_start=start, query_end=end,
            query_rows=end-start, prompt_query_rows=max(0, min(end, prompt_tokens)-start),
            generated_query_rows=max(0, end-max(start, prompt_tokens)),
            discarded_prefill_sample=row['discard'], body_matrix_flops=body_work(shapes,start,end),
            head_matrix_flops=shapes['full_vocabulary_head_flops_per_row']))
        intervals.append((start, end))
        actions += not row['discard']
    require(actions == len(valid), 'Actual action count differs')
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(end, merged[-1][1])
        else:
            merged.append([start, end])
    executed_body = sum(call['body_matrix_flops'] for call in calls)
    useful_body = sum(body_work(shapes, start, end) for start, end in merged)
    useful_head = actions * shapes['full_vocabulary_head_flops_per_row']
    return dict(schema='baseline32k_small_grpo_acting_inference_useful_work_v1',
        scope='One original terminal-validated acting request; no compactor/startup/learner work',
        request_id=witness['internal_engine_request_id'], prompt_tokens=prompt_tokens,
        returned_actions=actions, sampler_calls=len(calls), discarded_sampler_calls=len(discarded),
        uncached_executed_query_rows=sum(call['query_rows'] for call in calls),
        unique_uncached_query_rows=sum(end-start for start,end in merged),
        initial_cached_prefix_rows=records[0]['commit_observation']['num_computed_tokens'],
        executed_body_matrix_flops=executed_body, useful_body_matrix_flops=useful_body,
        repeated_body_matrix_flops=executed_body-useful_body,
        useful_returned_head_matrix_flops=useful_head,
        discarded_head_matrix_flops=len(discarded)*shapes['full_vocabulary_head_flops_per_row'],
        useful_inference_matrix_flops=useful_body+useful_head,
        executed_covered_matrix_flops=executed_body+len(calls)*shapes['full_vocabulary_head_flops_per_row'],
        query_intervals=merged, calls=calls, fast_prefill_enabled=False,
        counter_measured=False, whole_cycle_MFU_pct=None, numerical_qualified=False,
        training_quality_qualified=False,
        excludes=['prefix-cache reuse', 'replayed body from useful numerator',
            'discarded head from useful numerator', 'kernel padding', 'norms', 'RoPE',
            'softmax', 'sampling', 'elementwise activation/gating', 'diagnostic forwards'])


def self_check():
    shapes = shape_report()
    for window in (None, 1, 512):
        for start, end in ((0,1),(0,512),(500,530),(32700,32768)):
            direct = sum(p+1 if window is None else min(p+1,window) for p in range(start,end))
            require(pair_prefix(end,window)-pair_prefix(start,window) == direct, 'Pair sum differs')
    require(sum(row['shared_KV'] for row in shapes['layers']) == 20
            and sum(row['kind']=='full_attention' for row in shapes['layers']) == 7
            and shapes['full_vocabulary_head_flops_per_row'] == 805306368, 'Shape geometry differs')
    return dict(passed=True, CPU_only=True, framework_imports=0, GPU_calls=0,
        config_sha256=CONFIG_SHA,
        body_linear_flops_per_query=shapes['body_linear_flops_per_query'],
        full_vocabulary_head_flops_per_row=shapes['full_vocabulary_head_flops_per_row'],
        actual_density_payloads_read=0, actual_training_results=0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-check', action='store_true')
    args = parser.parse_args()
    print(json.dumps(self_check() if args.self_check else
        dict(default_off=True, framework_imports=0, GPU_calls=0), indent=2, allow_nan=False))
