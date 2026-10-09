"""Default-off stdlib reader for the exact three-update pointer-product pair.

The selected dense backward is unchanged. Exact trajectory and exported Adam
state are required before reporting a matched gain; this reader never promotes.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import resource
import struct
import sys
import threading
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
import analyze_sft_quality_pair_v1 as stats

HELPER_SHA = 'c0cf8454d238d2effac3463f88ac24d67de522e4b925950221b1c54468127693'
ENTRY = str(HERE / 'e2b_pointer_product_sft_resume_20261008.py')
ENTRY_SHA = 'd87e6aadb3f9196851e81592fdf2b2905e6e7922d6ed3c548175ec1f3bff5d2f'
SFT_SHA = 'cf3e42bef594938fd104645cf31c4993a28a2aea435dcdf9073bbbf36ea53746'
PLAN_SHA = 'c8e71478f469c30b97275663a329bd85d4052f16f2b9ecd276a863a7cbac70d7'
IDENTITY = ('model', 'precision', 'world_size', 'lora_rank', 'lora_alpha',
    'model_config_sha256', 'checkpoint_header_sha256', 'checkpoint_bytes',
    'huggingface_revision', 'torch', 'transformers', 'uuids', 'inputs_sha256',
    'input_helper_sha256', 'measurement_scope', 'assignment', 'attention',
    'softmax', 'checkpoint_cache', 'activation_storage', 'source_sha256',
    'native_prepared_cache', 'native_host_input_cache', 'example_order')
RESOURCES = ('gpus', 'cpu_threads', 'worker_threads', 'max_ram_gib',
    'max_gpu_memory_mib', 'environment', 'timeout_seconds', 'kind',
    'diagnostic_timing', 'measurement_scope', 'decision', 'protocol')
FINITE_PATTERN = {
    'BF16': re.compile(rb'(?=([\x80-\xff][\x7f\xff]))'),
    'F32': re.compile(rb'(?=([\s\S]{2}[\x80-\xff][\x7f\xff]))')}


def require(value, reason):
    if not value:
        raise ValueError(reason)


def near(actual, expected, reason):
    require(math.isfinite(actual) and math.isfinite(expected)
            and math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-9), reason)


def argument(command, name):
    flag = '--' + name
    require(command.count(flag) == 1, 'Missing or duplicate argument: ' + flag)
    return command[command.index(flag) + 1]


def archived(item, name):
    digest = item['job']['source_sha256'][name]
    return stats.read(item['path'] / 'sources' / digest), digest


def finite_payload(stream, length, dtype):
    size = {'BF16': 2, 'F32': 4}[dtype]
    require(length % size == 0, 'Misaligned tensor payload')
    while length:
        data = stream.read(min(length, 2**20))
        require(data, 'Truncated tensor payload')
        require(not any(m.start() % size == 0 for m in FINITE_PATTERN[dtype].finditer(data)),
                'Nonfinite exported tensor')
        length -= len(data)


def tensor_file(path):
    with path.open('rb') as stream:
        prefix = stream.read(8)
        require(len(prefix) == 8, 'Missing safetensor header')
        length = struct.unpack('<Q', prefix)[0]
        require(0 < length <= 2**20, 'Unbounded safetensor header')
        raw = stream.read(length)
        require(len(raw) == length, 'Truncated safetensor header')
        header = json.loads(raw)
        require('__metadata__' not in header and header, 'Unexpected safetensor metadata')
        base, cursor = 8 + length, 0
        steps = {}
        for name, value in sorted(header.items(), key=lambda item: item[1]['data_offsets'][0]):
            dtype, shape, (start, end) = value['dtype'], value['shape'], value['data_offsets']
            require(dtype in FINITE_PATTERN and all(type(x) is int and x >= 0 for x in shape),
                    'Unsupported tensor dtype/shape')
            require(start == cursor and end - start == math.prod(shape) * {'BF16': 2, 'F32': 4}[dtype],
                    'Tensor offsets/shape bytes differ')
            stream.seek(base + start)
            finite_payload(stream, end - start, dtype)
            if name.endswith('_step'):
                require(dtype == 'F32' and shape == [], 'Adam step must be an F32 scalar')
                stream.seek(base + start)
                steps[name] = struct.unpack('<f', stream.read(4))[0]
            cursor = end
        require(base + cursor == path.stat().st_size, 'Trailing or missing tensor payload')
    return header, steps


def equal_files(a, b):
    require(a.stat().st_size == b.stat().st_size, 'Exported file sizes differ')
    with a.open('rb') as left, b.open('rb') as right:
        while True:
            x, y = left.read(2**20), right.read(2**20)
            require(x == y, 'Exported file bytes differ: ' + a.name)
            if not x:
                break
    return {'selected_sha256': stats.sha(a), 'pointer_sha256': stats.sha(b),
            'bytes': a.stat().st_size, 'bytes_equal': True}


def expected_adapters(config):
    names = {}
    require(config['num_hidden_layers'] == 35 and len(config['layer_types']) == 35
            and config['hidden_size'] == 1536 and config['num_attention_heads'] == 8
            and config['num_key_value_heads'] == 1 and config['num_kv_shared_layers'] == 20,
            'Original E2B adapter architecture changed')
    for layer, kind in enumerate(config['layer_types']):
        width = config['global_head_dim'] if kind == 'full_attention' else config['head_dim']
        for projection in (('q_proj',) if layer >= 15 else ('q_proj', 'v_proj')):
            prefix = f'module.text_model.layers.{layer}.self_attn.{projection}.lora_'
            names[prefix + 'A.weight'] = [32, 1536]
            names[prefix + 'B.weight'] = [width * (8 if projection == 'q_proj' else 1), 32]
    require(len(names) == 100, 'Expected all100 original q/v adapter parameters')
    return names


def verify_runtime(witnesses, arm, plan, digest, original, rank_rows, local_layers):
    require([r['rank'] for r in witnesses] == list(range(6)), 'Runtime six-rank coverage changed')
    for rank, witness in enumerate(witnesses):
        require(witness['arm'] == arm and witness['completed'] is True
                and witness['plan_sha256'] == digest
                and witness['actual_original_SFT_argv'] == original
                and witness['backward'] == 'Original dense pointer-AV backward',
                'Runtime arm/plan/argv/backward changed')
        active = arm == 'pointer' and rank in (2, 3, 4)
        expected = (local_layers * 8, local_layers * 4) if active else (0, 0)
        require((witness['QK_calls'], witness['dP_calls']) == expected,
                'Pointer products lack exact intended rank/call coverage')
        layouts = {(x['operation'], x['tokens'], tuple(x['operand_stride'])) for x in witness['live_layouts']}
        tokens = {r['input_tokens'] for r in rank_rows[rank]}
        require(layouts == ({(op, t, (256, 2048, 1)) for op in ('QK', 'dP') for t in tokens}
                            if active else set()), 'Live product lengths/strides differ from actual rows')
        require(not active or all(7168 < t <= 8192 for t in tokens), 'Product length outside admission')


def admission(item, arm):
    job, launch, receipt, result = [item[key] for key in ('job', 'launch', 'receipt', 'result')]
    require(receipt['exit_code'] == 0 and receipt['reason'] == 'completed'
            and receipt['timed_out'] is False and not receipt.get('resource_violation')
            and result is not None and item['quality'] is None, 'Incomplete or wrong-scope job')
    require(receipt['label'] == job['label'] == item['path'].name
            and receipt['gpus'] == launch['gpus'] == job['gpus'] == list(range(6))
            and job['diagnostic_timing'] is False and 0 < receipt['wall_seconds'] <= job['timeout_seconds'],
            'Receipt/device/time scope differs')
    command = job['command']; planpath = argument(command, 'plan')
    require(command == [str(ROOT / 'benchmarks/.venv/bin/torchrun'), '--standalone', '--nproc-per-node=6',
            '--', ENTRY, '--run', '--plan', planpath, '--arm', arm, '--output', '{output}'],
            'Dispatch command changed')
    plan, digest = archived(item, planpath)
    require(digest == PLAN_SHA and plan['dispatch_admitted'] is True, 'Unreviewed or unadmitted plan')
    require(job['source_sha256'] == {**plan['source_sha256'], planpath: digest}
            and job['source_sha256'][ENTRY] == ENTRY_SHA
            and job['source_sha256'][plan['sft_worker']] == SFT_SHA, 'Original source closure changed')
    require(job['protocol'] == plan['protocol'] == {'measured_updates': 3, 'warmup_batch_index': 0,
            'measured_batch_indices': [0, 1, 2], 'global_input_tokens': 137389,
            'global_target_tokens': 2016, 'reset_state_between_measured_batches': False},
            'Original three-update protocol changed')
    require(launch['uuids'] == result['uuids'] == plan['uuids'] and len(set(plan['uuids'])) == 6
            and launch['environment']['CUDA_VISIBLE_DEVICES'].split(',') == plan['uuids']
            and len(launch['cores']) == job['cpu_threads'] == 24 and job['worker_threads'] == 4,
            'Actual environment/allocation differs')
    original = [str(item['path'] / 'worker') if x == '{output}' else x for x in plan['sft_arguments']]
    require(argument(original, 'repeats') == '3' and '--trajectory' in original
            and '--export-adapters' in original and '--quality-inputs' not in original,
            'Short arithmetic-preserving trajectory argv differs')
    for flag in ('model', 'attention', 'softmax', 'activation-storage', 'assignment', 'checkpoint-cache'):
        require(result[flag.replace('-', '_')] == argument(original, flag), 'Result/argv differs: ' + flag)
    require(result['model'] == 'e2b' and result['precision'] == 'BF16' and result['world_size'] == 6
            and result['lora_rank'] == 32 and result['lora_alpha'] == 64
            and result['trajectory'] and result['full_adapter_export']
            and not result['diagnostic_timing'] and result['campaign_mutations'] == 0
            and result['source_sha256'] == SFT_SHA and result['assignment'] == 'original'
            and result['example_order'] == list(range(6)), 'Original model/math/timing scope changed')
    require(result['softmax'] == 'window_pointer_av_4090' and result['checkpoint_cache'] == 'mlp_window_capacity'
            and result['attention'] == 'eager' and result['activation_storage'] == 'gpu'
            and result['profiled_repetition'] is None and 'heldout_quality' not in result,
            'Original selected attention/cache or diagnostic scope changed')
    fixture, input_sha = archived(item, argument(original, 'inputs'))
    require(result['inputs_sha256'] == input_sha and fixture['format'] == 'sft_varying_batches_v1'
            and len(fixture['batches']) == 6, 'Frozen varying input fixture differs')
    config, config_sha = archived(item, str(ROOT / 'models/gemma-4-E2B-it/config.json'))
    require(result['model_config_sha256'] == config_sha, 'Model config pin differs')
    expected = expected_adapters(config['text_config'])
    require([r['rank'] for r in result['per_rank']] == list(range(6))
            and len(result['aggregate']) == 3, 'Result rank/update coverage differs')
    rows = [rank['rows'] for rank in result['per_rank']]
    batch_sha = [hashlib.sha256(json.dumps(b, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
                 for b in fixture['batches']]
    scope = result['measurement_scope']
    require(scope['batch_sha256'] == batch_sha and scope['measured_batch_indices'] == [0, 1, 2]
            and scope['warmup_batch_index'] == 0
            and scope['state_protocol'] == 'separate first-batch warmup, restore initial adapters/AdamW before update1, then continuous AdamW',
            'Warmup/reset/changing-batch scope changed')
    for rank, rank_rows in enumerate(rows):
        require(len(rank_rows) == 4 and result['per_rank'][rank]['parameter_names'] == list(expected),
                'All four rows/all100 original LoRA names required')
        for index, row in enumerate(rank_rows):
            batch_index = max(0, index - 1); batch = fixture['batches'][batch_index]
            example = batch['examples'][rank]
            require(row['repetition'] == index and row['warmup'] == (index == 0)
                    and not row['profiled'] and row['optimizer_step'] == max(1, index)
                    and row['batch_index'] == batch_index and row['batch_sha256'] == batch_sha[batch_index]
                    and row['input_tokens'] == len(example['input_ids'])
                    and row['target_tokens'] == example['target_tokens']
                    and row['global_input_tokens'] == batch['global_input_tokens']
                    and row['global_target_tokens'] == batch['global_target_tokens'],
                    'Rank input/objective/optimizer schedule differs')
            require(math.isfinite(row['global_loss_contribution'])
                    and math.isfinite(row['adapter_grad_norm']) and row['adapter_grad_norm'] > 0
                    and re.fullmatch('[0-9a-f]{64}', row['gradient_sha256'])
                    and all(math.isfinite(row[k]) and row[k] >= 0 for k in
                        ('forward_seconds', 'backward_seconds', 'gradient_validation_clip_seconds',
                         'optimizer_seconds', 'final_sync_wait_seconds', 'step_seconds')),
                    'Nonfinite training loss/gradient/timing')
    for index, aggregate in enumerate(result['aggregate']):
        batch = fixture['batches'][index]
        require(len(batch['examples']) == 6 and batch['global_input_tokens'] == sum(len(e['input_ids']) for e in batch['examples'])
                and batch['global_target_tokens'] == sum(e['target_tokens'] for e in batch['examples'])
                and all(len(e['input_ids']) - e['loss_start'] == e['target_tokens'] for e in batch['examples']),
                'Original global supervised-token denominator differs')
        require(aggregate['repetition'] == index + 1 and aggregate['batch_index'] == index
                and aggregate['batch_sha256'] == batch_sha[index]
                and aggregate['input_tokens'] == batch['global_input_tokens']
                and aggregate['target_tokens'] == batch['global_target_tokens'], 'Aggregate input schedule differs')
        near(aggregate['loss'], math.fsum(r[index + 1]['global_loss_contribution'] for r in rows),
             'Aggregate loss is not all-rank supervised-token sum')
        near(aggregate['step_seconds'], max(r[index + 1]['step_seconds'] for r in rows), 'Aggregate step not rank-max')
    witnesses = [stats.read(item['path'] / f'worker/pointer-product-runtime-rank{rank}.json') for rank in range(6)]
    verify_runtime(witnesses, arm, plan, digest, original, rows, config['text_config']['layer_types'].count('sliding_attention'))
    loop = result['measured_loop']; raw = [r['measured_loop_energy'] for r in result['per_rank']]
    seconds = max(r['seconds'] for r in raw); joules = []
    for rank, interval in enumerate(raw):
        require(interval['method'] == 'NVML cumulative GPU board energy'
                and set(interval['per_gpu_joules']) == {plan['uuids'][rank]}, 'Board-energy identity changed')
        value = interval['per_gpu_joules'][plan['uuids'][rank]]
        require(value is not None and math.isfinite(value) and value > 0, 'Missing/nonfinite raw board energy')
        near(interval['joules'], value, 'Raw board-energy sum differs');joules.append(value)
    require(loop['updates'] == 3 and seconds > 0 and loop['input_tokens'] == 137389
            and loop['target_tokens'] == 2016, 'Loop coverage differs')
    near(loop['seconds'], seconds, 'Loop is not raw rank-max interval')
    near(loop['joules'], math.fsum(joules), 'Loop is not raw six-board energy sum')
    near(loop['input_tokens_per_second'], 137389 / seconds, 'Input token rate differs')
    near(loop['target_tokens_per_second'], 2016 / seconds, 'Target token rate differs')
    work = sum(row['useful_model_training_flops_estimate'] for rank_rows in rows for row in rank_rows[1:])
    require(loop['useful_model_training_flops_estimate_total'] == work
            == sum(r['useful_model_training_flops_estimate'] for r in result['aggregate']), 'Useful arithmetic ledger differs')
    near(loop['mean_update_seconds'], seconds / 3, 'Mean update duration differs')
    near(loop['estimated_useful_tflops'], work / seconds / 1e12, 'Useful FLOP rate differs')
    near(loop['estimated_mfu_pct_of_nominal_dense_bf16'], work / seconds / (1124.1e12) * 100, 'Useful nominal MFU differs')
    return plan, expected, witnesses


def verify_states(a, b, expected):
    full = [item['path'] / 'worker/adapters.full.safetensors' for item in (a, b)]
    exact = {'full_adapters': equal_files(*full), 'ranks': []}
    header, _ = tensor_file(full[0])
    require(set(header) == set(expected) and all(header[n]['dtype'] == 'BF16'
            and header[n]['shape'] == shape for n, shape in expected.items()), 'Full adapter coverage/shape changed')
    for rank in range(6):
        metas = [stats.read(item['path'] / f'worker/rank{rank}.training-state.json') for item in (a, b)]
        require(metas[0] == metas[1], 'Paired state export metadata differs')
        meta = metas[0];names = list(expected)
        require(meta['format'] == 'sft_local_adapter_adam_state_v1' and meta['rank'] == rank
                and meta['world_size'] == 6 and meta['parameter_names'] == names
                and meta['full_adapter_file'] == 'adapters.full.safetensors', 'Adam metadata rank/coverage differs')
        files = [item['path'] / f'worker/rank{rank}.training-state.safetensors' for item in (a, b)]
        state_exact = equal_files(*files); state, steps = tensor_file(files[0])
        wanted = {f'parameter_{i}' for i in range(100)} | {f'optimizer_{i}_{label}' for i in range(100)
                    for label in ('step', 'exp_avg', 'exp_avg_sq')}
        require(set(state) == set(meta['tensors']) == wanted and len(steps) == 100
                and all(value == 3.0 for value in steps.values()), 'Incomplete Adam state or step differs from3')
        for i, name in enumerate(names):
            for label in ('parameter', 'step', 'exp_avg', 'exp_avg_sq'):
                key = f'parameter_{i}' if label == 'parameter' else f'optimizer_{i}_{label}'
                shape, dtype = ([], 'F32') if label == 'step' else (expected[name], 'BF16')
                record = meta['tensors'][key]
                require(state[key]['shape'] == shape and state[key]['dtype'] == dtype
                        and record['parameter_name'] == name and record['global_shape'] == shape
                        and record['local_shape'] == shape and record['distributed'] is False
                        and record['dtype'] == ('torch.float32' if label == 'step' else 'torch.bfloat16')
                        and (label == 'parameter' or record['optimizer_key'] == label), 'Adam tensor metadata differs')
        gradients = [item['path'] / f'worker/rank{rank}.gradients.safetensors' for item in (a, b)]
        grad_exact = equal_files(*gradients); grad, _ = tensor_file(gradients[0])
        require(set(grad) == {f'parameter_{i}' for i in range(100)} and all(
            grad[f'parameter_{i}']['dtype'] == 'BF16' and grad[f'parameter_{i}']['shape'] == expected[name]
            for i, name in enumerate(names)), 'Final gradient export coverage differs')
        exact['ranks'].append({'rank': rank, 'training_state': state_exact, 'final_gradients': grad_exact,
                              'finite': True, 'parameter_count': 100, 'Adam_step': 3})
    return exact


def verify_pair(a, b):
    ra, rb = a['result'], b['result']
    for key in IDENTITY:
        require(ra[key] == rb[key], 'Paired model/math/runtime identity differs: ' + key)
    for key in RESOURCES:
        require(a['job'][key] == b['job'][key], 'Paired declared resource/protocol differs: ' + key)
    for key in ('boot_id', 'loaded_driver', 'uuids', 'environment', 'cores'):
        require(a['launch'][key] == b['launch'][key], 'Paired actual environment differs: ' + key)
    require(a['job']['source_sha256'] == b['job']['source_sha256'], 'Paired source archives differ')
    require(datetime.fromisoformat(a['receipt']['finished_utc']) <= datetime.fromisoformat(b['launch']['started_utc']),
            'The full-GPU performance arms overlap')
    initial = [r['initial_adapter_sha256'] for r in ra['per_rank']]
    require(initial == [r['initial_adapter_sha256'] for r in rb['per_rank']]
            and len(set(initial)) == 1 and re.fullmatch('[0-9a-f]{64}', initial[0]), 'Initial adapters differ')
    for x, y in zip(ra['per_rank'], rb['per_rank']):
        for left, right in zip(x['rows'], y['rows']):
            for key in ('global_loss_contribution', 'gradient_sha256', 'adapter_grad_norm',
                        'nonzero_lora_a_gradient_count', 'optimizer_step', 'input_tokens', 'target_tokens',
                        'batch_index', 'batch_sha256', 'useful_model_training_flops_estimate'):
                require(left[key] == right[key], 'Exact warmup/update trajectory differs: ' + key)
    for x, y in zip(ra['aggregate'], rb['aggregate']):
        for key in ('loss', 'batch_index', 'batch_sha256', 'input_tokens', 'target_tokens',
                    'useful_model_training_flops_estimate'):
            require(x[key] == y[key], 'Exact aggregate trajectory differs: ' + key)


def analyze(control, candidate):
    require(stats.sha(HERE / 'analyze_sft_quality_pair_v1.py') == HELPER_SHA, 'Pinned stdlib archive helper changed')
    a, b = [stats.load_job(path) for path in (control, candidate)]
    pa, pb = admission(a, 'selected'), admission(b, 'pointer')
    require(pa[:2] == pb[:2], 'Archived plan/adapter architecture differs')
    verify_pair(a, b)
    exports = verify_states(a, b, pa[1])
    loops = [item['result']['measured_loop'] for item in (a, b)]
    evidence = [Path(__file__), HERE / 'analyze_sft_quality_pair_v1.py']
    for item in (a, b):
        evidence += [item['path'] / name for name in ('job.json', 'launch.json', 'receipt.json', 'worker/result.json')]
        evidence += list((item['path'] / 'worker').glob('*.json'))
    return {'schema': 'e2b_pointer_product_SFT_three_update_readout_resume_20261008_v1',
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'status': 'EXACT_THREE_UPDATE_TRAJECTORY_AND_ADAM_STATE_VERIFIED',
        'automatic_promotion': False, 'control': str(control), 'candidate': str(candidate),
        'plan_sha256': PLAN_SHA, 'decision': pa[0]['decision'], 'protocol': pa[0]['protocol'],
        'source_archives_verified': [len(item['job']['source_sha256']) for item in (a, b)],
        'runtime_witnesses': [pa[2], pb[2]], 'matched_identity_fields': list(IDENTITY),
        'exact_trajectory': {'all24_rank_rows_including_warmup_loss_and_gradient_equal': True,
            'all3_aggregate_losses_equal': True, 'all6_initial_adapter_digests_equal': True,
            'all_final_adapter_Adam_and_gradient_file_bytes_equal': True}, 'export_state': exports,
        'performance': {'selected': loops[0], 'pointer': loops[1],
            'throughput_change_pct': 100 * (loops[1]['input_tokens_per_second'] / loops[0]['input_tokens_per_second'] - 1),
            'training_time_change_pct': 100 * (loops[1]['seconds'] / loops[0]['seconds'] - 1),
            'training_energy_change_pct': 100 * (loops[1]['joules'] / loops[0]['joules'] - 1),
            'joules_per_input_token': [l['joules'] / 137389 for l in loops],
            'joules_per_target_token': [l['joules'] / 2016 for l in loops]},
        'pipeline_wall_seconds': [item['receipt']['wall_seconds'] for item in (a, b)],
        'evidence_sha256': {str(path): stats.sha(path) for path in evidence},
        'limits': ['One matched three-update trajectory, with all represented state exact; no convergence or universal repeatability claim.',
            'No new heldout evaluation. Reusing prior selected-path quality evidence requires preserved math/state and root review.',
            'Original compact-backward strict numerical and quality uncertainty are separate and unchanged.',
            'Measured loop uses raw rank-max duration and six-board energy; excludes setup, warmup and final export.',
            'No automatic configuration promotion, new bandwidth counters or physical-limit certificate.']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--control', type=Path)
    parser.add_argument('--candidate', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    if not args.run:
        print(json.dumps({'status': 'prepared_only', 'GPU_calls': 0, 'automatic_promotion': False}))
        return
    require(args.control and args.candidate and args.output, 'Declare both jobs and an exclusive output')
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    require({36, 37}.issubset(os.sched_getaffinity(0)), 'Declared CPU36/37 unavailable')
    os.sched_setaffinity(0, {36, 37})
    began, stop = time.monotonic(), threading.Event()
    def guard():
        while not stop.wait(.1):
            if time.monotonic() - began > 110 or resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 > 2 * 2**30:
                os._exit(86)
    watcher = threading.Thread(target=guard, daemon=True);watcher.start()
    try:
        report = analyze(args.control.resolve(), args.candidate.resolve())
        report['CPU_resources'] = {'affinity': sorted(os.sched_getaffinity(0)), 'max_CPU_threads': 2,
            'wall_seconds': time.monotonic() - began, 'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            'RAM_cap_GiB': 2, 'worker_timeout_seconds': 110, 'Torch_imports': 0, 'GPU_contexts': 0}
        with args.output.open('x') as stream:
            json.dump(report, stream, indent=2, allow_nan=False);stream.write('\n')
        print(json.dumps({'status': report['status'], 'output': str(args.output), 'sha256': stats.sha(args.output),
                          'performance': report['performance'], 'CPU_resources': report['CPU_resources']}))
    finally:
        stop.set();watcher.join(timeout=1)


if __name__ == '__main__':
    main()
