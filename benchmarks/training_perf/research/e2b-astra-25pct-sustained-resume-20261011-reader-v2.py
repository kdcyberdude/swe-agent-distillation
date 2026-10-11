"""Independent bounded count/endpoint-metadata/cleanup reader. Never promotes quality."""
import argparse
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREFIX = 'e2b-astra-25pct-sustained-resume-20261011'
UPDATES = 432
READ_LIMIT = 96 * 2**20


def require(value, message):
    if not value:
        raise ValueError(message)


class Reads:
    def __init__(self):
        self.bytes = 0

    def read(self, path, expected=None):
        path = Path(path)
        self.bytes += path.stat().st_size
        require(self.bytes <= READ_LIMIT, '96MiB metadata budget exceeded; request a separately bounded stage')
        raw = path.read_bytes()
        if expected is not None:
            require(hashlib.sha256(raw).hexdigest() == expected, 'Pinned metadata differs: ' + str(path))
        return json.loads(raw)


def close(a, b):
    return math.isfinite(a) and math.isfinite(b) and abs(a - b) <= 1e-9 * max(1, abs(a), abs(b))


def verify(result, cache, states, controller, plan, fixture, expected_plan_sha):
    require(result['world_size'] == 6 and result['uuids'] == plan['uuids'], 'Exact six-rank allocation')
    require(result['model'] == 'e2b' and result['precision'] == 'BF16' and result['trajectory'] is True
            and result['full_adapter_export'] is True and result['diagnostic_timing'] is False
            and result['assignment'] == 'original' and result['attention'] == 'eager'
            and result['softmax'] == 'window_pointer_av_4090'
            and result['checkpoint_cache'] == 'mlp_window_capacity'
            and result['campaign_mutations'] == 0, 'Original SFT objective/route')
    require(len(result['aggregate']) == UPDATES and len(result['per_rank']) == len(cache) == len(states) == 6,
            'All432 updates and six rank witnesses')
    require(controller['exit_code'] == 0 and controller['timed_out'] is False
            and controller['owned_process_group_closed'] is True
            and 0 < controller['seconds'] <= 920 and controller['plan_sha256'] == expected_plan_sha
            and controller['inherited48_endpoint_quality'] is False, 'Owned child completion/cleanup')
    require(controller['worker_sha256'] == plan['source_sha256'][plan['cache_entry']]
            and controller['controller_sha256'] == plan['source_sha256'][plan['sustained_controller']], 'Executed controller/worker sources')
    batches = fixture['batches']
    require(len(batches) == 6, 'Original six global batches')
    batch_hashes = [hashlib.sha256(json.dumps(b, sort_keys=True, separators=(',', ':')).encode()).hexdigest() for b in batches]
    total_flops, loop_seconds, loop_joules = 0, [], []
    names = None
    for rank, (report, witness, state) in enumerate(zip(result['per_rank'], cache, states)):
        require(report['rank'] == witness['rank'] == state['rank'] == rank, 'Rank order')
        rows = report['rows']
        require(len(rows) == UPDATES + 1, 'One warmup plus432 productive updates')
        active = rank in (0, 1, 5)
        cap = (30 if active else 23) * 2**30
        actual_uuid = witness['UUID']
        if not actual_uuid.startswith('GPU-'):
            actual_uuid = 'GPU-' + actual_uuid
        require(actual_uuid == plan['uuids'][rank] and witness['capability'] == ([12, 0] if active else [8, 9])
                and witness['completed'] is True and witness['candidate_active'] is active
                and witness['cache_arm'] == 'av' and witness['configure_calls'] == 1
                and witness['original_configure_restored'] is True and witness['NCCL_closed'] is True
                and witness['cast_or_clone_added'] is False and witness['original_SFT_source_forks'] == 0
                and witness['plan_sha256'] == expected_plan_sha
                and witness['entry_sha256'] == plan['source_sha256'][plan['cache_entry']], 'Cache source/route/cleanup')
        require(0 < witness['peak_allocated_GPU_bytes'] <= witness['peak_reserved_GPU_bytes'] <= cap, 'Original memory cap')
        mlp_totals = dict(saved_calls=0, reused_calls=0, saved_output_bytes=0, avoided_matrix_flops=0)
        projections = {str(i): ['gate_proj', 'up_proj', 'down_proj'] if active or i < 15 or i % 2 == 0 else ['down_proj'] for i in range(35)}
        metadata = report['checkpoint_cache']
        require(metadata['mode'] == 'mlp_window_capacity' and metadata['layer_indices'] == list(range(35))
                and metadata['projections'] == projections, 'Original MLP selector')
        for index, row in enumerate(rows):
            batch_index = max(0, index - 1) % 6
            batch = batches[batch_index]
            require(row['repetition'] == index and row['warmup'] is (index == 0)
                    and row['optimizer_step'] == max(1, index) and row['batch_index'] == batch_index
                    and row['batch_sha256'] == batch_hashes[batch_index], 'Continuous Adam count/original batch identity')
            examples = batch['examples'][rank::6]
            tokens = sum(len(e['input_ids']) for e in examples)
            targets = sum(len(e['input_ids']) - e['loss_start'] for e in examples)
            require(row['input_tokens'] == tokens and row['target_tokens'] == targets
                    and row['global_input_tokens'] == batch['global_input_tokens']
                    and row['global_target_tokens'] == batch['global_target_tokens'], 'Original useful token counts')
            require(0 < row['adapter_grad_norm'] < float('inf') and math.isfinite(row['global_loss_contribution'])
                    and (index < 2 or row['nonzero_lora_a_gradient_count'] > 0), 'Finite genuine gradient updates')
            require(0 < row['peak_allocated_bytes'] <= row['peak_reserved_bytes'] <= cap, 'Per-update allocator cap')
            widths = [(6144 if i < 15 else 12288) if name != 'down_proj' else 1536 for i, pp in enumerate(projections.values()) for name in pp]
            expected = dict(saved_calls=len(widths), reused_calls=len(widths), saved_output_bytes=2*tokens*sum(widths),
                            avoided_matrix_flops=sum(2*tokens*1536*(6144 if i < 15 else 12288) for i, pp in enumerate(projections.values()) for _ in pp))
            require(row['checkpoint_cache_observation'] == expected, 'Original MLP save/replay arithmetic')
            for key, value in expected.items():
                mlp_totals[key] += value
            if index:
                total_flops += row['useful_model_training_flops_estimate']
        require(metadata['counts'] == mlp_totals, 'Full433-pass MLP counters')
        av = metadata.get('attention_av_cache')
        require(witness['attention_av_cache'] == av, 'Runtime cache identity')
        if active:
            require(av['counts']['saved_calls'] == av['counts']['reused_calls'] == 15155 and len(av['records']) == 15155
                    and av['output_dtype'] == 'torch.bfloat16' and av['cast_or_clone_added'] is False, 'Exact433x35 AV count')
            width_order = plan['sustained_layer_widths']
            require(width_order.count(256) == 28 and width_order.count(512) == 7, 'Original local/global layer geometry')
            saved, avoided = 0, 0
            for ordinal, record in enumerate(av['records']):
                tokens = rows[ordinal // 35]['input_tokens']
                width = width_order[ordinal % 35]
                require(record == dict(ordinal=ordinal, tokens=tokens, width=width, probability_shape=[8,tokens,tokens],
                        probability_stride=[tokens*tokens,tokens,1],value_shape=[8,tokens,width],value_stride=[0,width,1],
                        output_shape=[8,tokens,width],output_stride=[tokens*width,width,1],dtype='torch.bfloat16',
                        output_bytes=8*tokens*width*2,is_recompute=False), 'AV represented output geometry')
                saved += record['output_bytes']
                avoided += 2*8*tokens*tokens*width
            require(av['counts']['saved_output_bytes'] == saved and av['counts']['avoided_matrix_flops'] == avoided, 'AV byte/work counters')
        else:
            require(av is None, 'SM89 cache route unchanged')
        require(state['format'] == 'sft_local_adapter_adam_state_v1' and state['world_size'] == 6
                and state['full_adapter_file'] == 'adapters.full.safetensors'
                and len(state['parameter_names']) == 100 and len(set(state['parameter_names'])) == 100
                and len(state['tensors']) == 400, 'Full100-adapter/400-tensor endpoint metadata')
        if names is None:
            names = state['parameter_names']
        require(state['parameter_names'] == names == report['parameter_names'], 'All-rank adapter names')
        for i, name in enumerate(names):
            require('lora_' in name, 'Adapter-only endpoint')
            for key in (f'parameter_{i}', f'optimizer_{i}_step', f'optimizer_{i}_exp_avg', f'optimizer_{i}_exp_avg_sq'):
                require(state['tensors'][key]['parameter_name'] == name, 'Complete named Adam endpoint')
        loop_seconds.append(report['measured_loop_energy']['seconds'])
        loop_joules.append(report['measured_loop_energy']['joules'])
    for index, aggregate in enumerate(result['aggregate']):
        require(aggregate['repetition'] == index + 1 and aggregate['batch_index'] == index % 6
                and aggregate['batch_sha256'] == batch_hashes[index % 6], 'Aggregate original batch sequence')
    loop = result['measured_loop']
    seconds = max(loop_seconds)
    require(all(math.isfinite(s) and s > 0 for s in loop_seconds), 'Finite positive rank loop intervals')
    require(total_flops == 182163126983196672, 'Original432-update useful FLOP count; no replay inflation')
    require(loop['updates'] == 432 and loop['input_tokens'] == 19759680 and loop['target_tokens'] == 336888
            and close(loop['seconds'], seconds) and close(loop['useful_model_training_flops_estimate_total'], total_flops)
            and close(loop['input_tokens_per_second'], 19759680 / seconds), 'Whole contiguous productive interval accounting')
    mfu = 100 * total_flops / seconds / (1124.1e12)
    require(close(loop['estimated_mfu_pct_of_nominal_dense_bf16'], mfu), 'Fixed useful BF16 reference')
    if all(j is not None for j in loop_joules):
        require(all(math.isfinite(j) and j > 0 for j in loop_joules)
                and close(loop['joules'], sum(loop_joules)), 'Same-loop board energy sum')
    else:
        require(loop['joules'] is None, 'Partial energy cannot become all-board energy')
    return dict(status='SUSTAINED_COUNTS_ENDPOINT_METADATA_CLEANUP_PASS_PAYLOAD_QUALITY_HELD', updates=432,
                productive_seconds=seconds, useful_MFU_pct=mfu, duration_threshold_pass=seconds >= 600,
                MFU_threshold_pass=mfu >= 25, endpoint_metadata_pass=True, endpoint_payload_finite_pass=False,
                absolute_numerical_qualification=False, endpoint432_quality_qualification=False,
                inherited48_quality=False, automatic_promotion=False, goal_complete=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"status":"DEFAULT_OFF","framework_imports":0,"payload_reads":0}')
        return
    require(args.plan.resolve() == HERE / (PREFIX + '-reader-admitted-v2.json'), 'Exact root reader admission required')
    reads = Reads()
    prepared = reads.read(HERE / (PREFIX + '-reader-PREP-v2.json'))
    plan = reads.read(args.plan)
    require(plan['default_off'] is False and plan['dispatch_allowed'] is True, 'Explicit CPU root admission')
    mutable = {'default_off', 'dispatch_allowed', 'metadata_paths', 'metadata_sha256', 'root_source_runtime_gate'}
    require(set(plan) == set(prepared), 'Exact reader preparation fields')
    for key, value in prepared.items():
        if key not in mutable:
            require(plan[key] == value, 'Protected reader preparation: ' + key)
    gate = plan['root_source_runtime_gate']
    review = reads.read(gate['path'], gate['sha256'])
    require(review['actual_closed_source_archive_verified'] is True
            and review['original_all_six_lease_runtime_verified'] is True
            and review['source_changes_only_declared_counts_routes'] is True,
            'Closed archived-source/runtime root gate required before independent metadata interpretation')
    required = {'receipt', 'result', 'controller', 'operation_plan', 'fixture'}
    required.update(f'{kind}{rank}' for kind in ('cache', 'state') for rank in range(6))
    require(set(plan['metadata_paths']) == required, 'Exact complete metadata roles')
    require(set(plan['metadata_sha256']) == set(plan['metadata_paths'].values()), 'Every consumed metadata path pinned')
    values = {name: reads.read(path, plan['metadata_sha256'][path]) for name, path in plan['metadata_paths'].items()}
    require(values['receipt']['exit_code'] == 0 and values['receipt']['timed_out'] is False, 'Actual closed GPU queue receipt')
    result = verify(values['result'], [values[f'cache{r}'] for r in range(6)], [values[f'state{r}'] for r in range(6)],
                    values['controller'], values['operation_plan'], values['fixture'], plan['metadata_sha256'][plan['metadata_paths']['operation_plan']])
    result['metadata_bytes_read'] = reads.bytes
    result['source_runtime_gate'] = gate
    result['source_runtime_verification_scope'] = 'Pinned separate root archive/runtime gate, not independently repeated here'
    require(not args.output.exists(), 'Fresh independent reader output')
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
