"""Default-off CPU admission of four retained native E2B RMSNorm fixtures.

Checks completed source/trajectory witnesses and streams finite tensor bytes.
It does not evaluate a norm, load a model, time training, or qualify a VJP.
"""
import argparse
import array
import ast
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import struct
import sys
import threading
import time

from e2b_pointer_profile_readout_v2_resume_20261008 import argument, read, require, sha

HERE = Path(__file__).resolve().parent
ROW_KEYS = ('repetition', 'warmup', 'global_loss_contribution', 'gradient_sha256',
    'adapter_grad_norm', 'optimizer_step', 'nonzero_lora_a_gradient_count',
    'input_tokens', 'target_tokens', 'batch_index', 'batch_sha256',
    'global_input_tokens', 'global_target_tokens')
IDENTITY = ('model', 'precision', 'world_size', 'lora_rank', 'lora_alpha',
    'model_config_sha256', 'checkpoint_header_sha256', 'checkpoint_bytes',
    'huggingface_revision', 'torch', 'transformers', 'uuids', 'inputs_sha256',
    'input_helper_sha256', 'assignment', 'attention', 'softmax',
    'checkpoint_cache', 'activation_storage', 'source_sha256')


def unique_object(pairs):
    require(len({key for key, _ in pairs}) == len(pairs), 'Duplicate JSON key')
    return dict(pairs)


def fixture_bytes(path, expected):
    """Validate complete little-endian BF16/F32 bytes without framework tensors."""
    path = Path(path)
    with path.open('rb') as stream:
        prefix = stream.read(8)
        require(len(prefix) == 8, 'Incomplete safetensors prefix')
        length = struct.unpack('<Q', prefix)[0]
        require(0 < length <= 1 << 20, 'Unbounded safetensors header')
        raw_header = stream.read(length)
        require(len(raw_header) == length, 'Incomplete safetensors header')
        header = json.loads(raw_header, object_pairs_hook=unique_object)
        require(set(header) == set(expected), 'Missing or extra native norm tensors')
        base = 8 + length
        extents, result = [], {}
        for name, spec in header.items():
            require(set(spec) == {'shape', 'dtype', 'data_offsets'}, 'Unexpected tensor header')
            shape, dtypes = expected[name]
            require(spec['shape'] == shape and spec['dtype'] in dtypes, 'Tensor shape/dtype differs: ' + name)
            start, end = spec['data_offsets']
            size = 2 if spec['dtype'] == 'BF16' else 4
            require(type(start) is int and type(end) is int and 0 <= start <= end
                    and end - start == math.prod(shape) * size, 'Tensor byte extent differs: ' + name)
            extents.append((start, end, name))
        cursor = 0
        for start, end, name in sorted(extents):
            require(start == cursor, 'Tensor extents overlap or contain gaps')
            cursor = end
            spec = header[name]
            size, code, exponent = (2, 'H', 0x7f80) if spec['dtype'] == 'BF16' else (4, 'I', 0x7f800000)
            stream.seek(base + start)
            digest, remaining = hashlib.sha256(), end - start
            while remaining:
                chunk = stream.read(min(1 << 20, remaining))
                require(chunk and len(chunk) % size == 0, 'Incomplete tensor payload')
                digest.update(chunk)
                words = array.array(code)
                words.frombytes(chunk)
                if sys.byteorder != 'little':
                    words.byteswap()
                require(not any(value & exponent == exponent for value in words), 'Nonfinite tensor: ' + name)
                remaining -= len(chunk)
            result[name] = {**spec, 'elements': math.prod(spec['shape']),
                            'payload_sha256': digest.hexdigest(), 'finite': True}
        require(path.stat().st_size == base + cursor, 'Unexpected safetensors trailing bytes')
    return {'file_sha256': sha(path), 'header_sha256': hashlib.sha256(raw_header).hexdigest(),
            'bytes': path.stat().st_size, 'tensors': result}


def repeated_rows(result, reference):
    require(all(result[key] == reference[key] for key in IDENTITY)
            and result['world_size'] == 6 and result['campaign_mutations'] == 0,
            'Original model/math/input/runtime identity differs')
    require([row['rank'] for row in result['per_rank']] == list(range(6)), 'Missing or duplicate rank')
    repeated = []
    for rank, observed in enumerate(result['per_rank']):
        control = reference['per_rank'][rank]
        require(observed['initial_adapter_sha256'] == control['initial_adapter_sha256']
                and observed['parameter_names'] == control['parameter_names']
                and len(observed['rows']) == 2, 'Same-rank initial state or schedule differs')
        for repetition, (row, old) in enumerate(zip(observed['rows'], control['rows'][:2])):
            require(all(row[key] == old[key] for key in ROW_KEYS)
                    and row['repetition'] == repetition and row['profiled'] is False
                    and math.isfinite(row['adapter_grad_norm']) and row['adapter_grad_norm'] > 0,
                    'Exact original loss/gradient/optimizer/batch witness differs')
        repeated.append({'rank': rank, 'warmup_and_update1_exact': True})
    return repeated


def analyze(path, reader_plan):
    path = Path(path).resolve()
    require(str(path) == reader_plan['capture_job'], 'Wrong future capture job')
    require(reader_plan['reader_sha256'] == sha(__file__), 'Reader differs from prespecification')
    for name, digest in reader_plan['source_sha256'].items():
        require(sha(name) == digest, 'Pinned CPU helper/source differs')
    preparation = read(reader_plan['capture_preparation'])
    require(sha(reader_plan['capture_preparation']) == reader_plan['capture_preparation_sha256'],
            'Capture preparation differs')
    job, launch, receipt = [read(path / name) for name in ('job.json', 'launch.json', 'receipt.json')]
    require(sha(path / 'job.json') == launch['job_sha256']
            and job['source_sha256'] == launch['source_sha256'], 'Archived launch differs')
    for name, digest in job['source_sha256'].items():
        require(sha(path / 'sources' / digest) == digest, 'Archived capture source differs: ' + name)
    command = job['command']
    entry = str(HERE / 'e2b_norm_capture_resume_20261008.py')
    require(command.count(entry) == 1 and command.count('--run') == 1
            and argument(command, 'nproc-per-node') == '6'
            and argument(command, 'output') == '{output}'
            and argument(command, 'plan') == reader_plan['capture_admitted_plan'], 'Capture command differs')
    actual = [item.replace('{output}', str(path / 'worker')) for item in command]
    require(actual == launch['command'] == receipt['command'], 'Actual capture argv differs')
    require(job['gpus'] == launch['gpus'] == receipt['gpus'] == list(range(6)), 'Exclusive six-board capture required')
    require(receipt['exit_code'] == 0 and receipt['reason'] == 'completed'
            and receipt['timed_out'] is False and not receipt.get('resource_violation')
            and 0 < receipt['wall_seconds'] <= 120, 'Capture failed its completion/resource bound')
    plan_path = argument(command, 'plan')
    digest = job['source_sha256'][plan_path]
    plan = read(path / 'sources' / digest)
    require(plan['dispatch_admitted'] is True, 'Capture was preparation-only')
    for key, value in preparation.items():
        if key not in ('dispatch_admitted', 'source_sha256'):
            require(plan[key] == value, 'Frozen native capture contract differs: ' + key)
    require(all(plan['source_sha256'].get(name) == value for name, value in preparation['source_sha256'].items())
            and job['source_sha256'] == dict(plan['source_sha256'], **{plan_path: digest}), 'Capture source closure differs')
    require(launch['uuids'] == plan['uuids'], 'Actual device order differs')
    for key in ('cpu_threads', 'worker_threads', 'max_ram_gib', 'timeout_seconds', 'max_gpu_memory_mib'):
        require(job[key] == preparation['resources'][key], 'Capture resources differ: ' + key)
    original = (path / 'sources' / plan['source_sha256'][plan['sft_worker']]).read_text()
    patch = plan['observer_patch']
    require(original.count(patch['old']) == 1, 'Observer seam is not unique')
    fork = original.replace(patch['old'], patch['new'], 1)
    require(hashlib.sha256(fork.encode()).hexdigest() == plan['executed_source_fork_sha256'], 'Executed observation fork differs')
    reference_path = Path(reader_plan['reference_job'])
    anchor_path = Path(reader_plan['qualification_anchor'])
    require(sha(anchor_path) == reader_plan['qualification_anchor_sha256'], 'Qualified reference anchor differs')
    anchor = read(anchor_path)
    require(anchor['status'] == 'EXACT_THREE_UPDATE_TRAJECTORY_AND_ADAM_STATE_VERIFIED'
            and anchor['candidate'] == str(reference_path)
            and anchor['evidence_sha256'][str(reference_path / 'worker/result.json')] == reader_plan['reference_result_sha256'],
            'Reference lacks qualified exact-trajectory binding')
    require(plan['repeatability_reference_job'] == str(reference_path)
            and sha(reference_path / 'worker/result.json') == reader_plan['reference_result_sha256']
            and sha(reference_path / 'receipt.json') == reader_plan['reference_receipt_sha256'], 'Original reference binding differs')
    reference_receipt = read(reference_path / 'receipt.json')
    require(reference_receipt['exit_code'] == 0 and reference_receipt['reason'] == 'completed'
            and not reference_receipt.get('timed_out') and not reference_receipt.get('resource_violation'), 'Reference incomplete')
    reference, result = read(reference_path / 'worker/result.json'), read(path / 'worker/result.json')
    repeated = repeated_rows(result, reference)
    argv = [str(path / 'worker') if value == '{output}' else value for value in plan['sft_arguments']]
    expected_arguments = {'model': 'e2b', 'attention': 'eager', 'softmax': 'window_pointer_av_4090',
        'assignment': 'original', 'activation-storage': 'gpu', 'checkpoint-cache': 'mlp_window_capacity', 'repeats': '1'}
    require(all(argument(argv, name) == value for name, value in expected_arguments.items())
            and '--trajectory' in argv and '--quality-inputs' not in argv and '--profile' not in argv,
            'Native capture SFT objective differs')
    witnesses = []
    for rank in range(6):
        native = read(path / f'worker/norm-capture-runtime-rank{rank}.json')
        pointer = read(path / f'worker/pointer-product-runtime-rank{rank}.json')
        require(native['schema'] == 'e2b_actual_norm_capture_runtime_v1' and native['rank'] == rank
                and native['completed'] is True and native['plan_sha256'] == digest
                and native['entry_source_sha256'] == job['source_sha256'][entry]
                and native['executed_source_fork_sha256'] == plan['executed_source_fork_sha256']
                and native['original_forward_method_restored'] is True
                and native['observer_gradient_replacements'] == 0
                and native['diagnostic_only'] is True and native['automatic_promotion'] is False,
                'Native capture source/runtime witness differs')
        require(pointer['rank'] == rank and pointer['arm'] == 'pointer' and pointer['completed'] is True
                and pointer['plan_sha256'] == digest and pointer['actual_original_SFT_argv'] == argv
                and pointer['backward'] == 'Original dense pointer-AV backward'
                and (pointer['QK_calls'] > 0 and pointer['dP_calls'] > 0 if rank in (2, 3, 4)
                     else pointer['QK_calls'] == pointer['dP_calls'] == 0), 'Selected pointer coverage/argv differs')
        require(set(native['modules']) == set(plan['modules']) if rank == 2 else native['modules'] == {},
                'Capture escaped rank2 or four-module scope')
        witnesses.append({'native': native, 'pointer': pointer})
    fixture = path / 'worker/rank2.norm-cases.safetensors'
    runtime = witnesses[2]['native']
    require(runtime['fixture']['path'] == str(fixture) and runtime['fixture']['sha256'] == sha(fixture),
            'Retained norm fixture binding differs')
    tokens = result['per_rank'][2]['rows'][1]['input_tokens']
    require(7168 < tokens <= 8192, 'Unexpected retained E2B token geometry')
    expected, cases = {}, []
    for name in plan['modules']:
        spec, record = plan['module_shapes_expected'][name], runtime['modules'][name]
        width = spec['last_dim']
        shape = [1, tokens, width] if '.self_attn.' not in name else [1, tokens, 1 if '.v_norm' in name else 8, width]
        require(record['shape'] == shape and record['dtype'] == 'torch.bfloat16'
                and record['device'] == 'cuda:2' and record['eps'] == 1e-6
                and record['with_scale'] is spec['with_scale'] and record['weight_requires_grad'] is False
                and record['incoming_observations'] == 1, 'Actual native module contract differs: ' + name)
        for key in ('stride', 'incoming_stride'):
            require(len(record[key]) == len(shape) and all(type(x) is int and x >= 0 for x in record[key]), 'Invalid recorded stride')
        require(all(size == 1 or stride == math.prod(shape[index + 1:])
                    for index, (size, stride) in enumerate(zip(shape, record['stride']))),
                'Native norm input is not contiguous before attention transpose')
        for suffix in ('.X', '.Y', '.gY'):
            expected[name + suffix] = (shape, {'BF16'})
        if spec['with_scale']:
            expected[name + '.W'] = ([width], {'BF16', 'F32'})
        cases.append({'module': name, **record, 'scope': 'Original X/W/Y plus incoming gY; no retained native gX'})
    retained = fixture_bytes(fixture, expected)
    for case in cases:
        case['tensors'] = {name: data for name, data in retained['tensors'].items() if name.startswith(case['module'] + '.')}
    return {'schema': 'e2b_actual_norm_capture_readout_v1', 'status': 'NATIVE_NORM_FIXTURES_SOURCE_AND_TRAJECTORY_ADMITTED',
        'created_utc': datetime.now(timezone.utc).isoformat(), 'capture': str(path),
        'captured_rank': 2, 'captured_update': 1, 'cases': cases, 'fixture': retained,
        'same_implementation_repeatability': repeated, 'runtime_witnesses': witnesses,
        'NCCL_cleanup_evidence': 'Completed wrapper witnesses follow original SFT.main normal return; pinned original SFT closes all six process groups before return.',
        'native_gX_retained': False, 'isolated_native_VJP_qualified': False,
        'candidate_qualified': False, 'automatic_promotion': False,
        'performance_evidence': False, 'quality_evidence': False,
        'source_snapshot_count': len(job['source_sha256']),
        'capture_wall_seconds': receipt['wall_seconds'], 'capture_budget_seconds': 120,
        'evidence_sha256': {str(file): sha(file) for file in (Path(__file__),
            path / 'job.json', path / 'launch.json', path / 'receipt.json', path / 'worker/result.json',
            reference_path / 'worker/result.json', reference_path / 'receipt.json')},
        'limits': ['Finite captured native operands and same-state guards only; no recomputed norm reference or candidate arithmetic.',
            'An isolated native/candidate norm VJP must later use these common represented X/W/gY with declared tolerances.',
            'Individually proved RMSNorm source costs motivate capture; overall profile95% coverage and original180s budget remain failed.',
            'Original --trajectory may export per-rank adapter/Adam state; this reader does not infer absent exports.']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--job', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    if not args.run:
        print(json.dumps({'status': 'prepared_only', 'Torch_imports': 0, 'GPU_calls': 0,
                          'tensor_payload_reads': 0, 'automatic_promotion': False}))
        return
    require(args.plan and args.job and args.output, 'Declare sealed plan, future capture and exclusive output')
    reader_plan = read(args.plan)
    require(reader_plan['dispatch_admitted'] is True, 'Norm capture CPU readout is preparation-only')
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    os.sched_setaffinity(0, {44, 45})
    began, stop = time.monotonic(), threading.Event()
    def guard():
        while not stop.wait(.1):
            if time.monotonic() - began > 110 or resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 > 2 * 1024**3:
                os._exit(86)
    watcher = threading.Thread(target=guard, daemon=True)
    watcher.start()
    result = analyze(args.job, reader_plan)
    stop.set()
    watcher.join(timeout=1)
    result['reader_plan_sha256'] = sha(args.plan)
    result['CPU_resources'] = {'affinity': sorted(os.sched_getaffinity(0)),
        'wall_seconds': time.monotonic() - began, 'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        'RAM_cap_GiB': 2, 'worker_timeout_seconds': 110, 'Torch_imports': 0, 'GPU_calls': 0, 'models_loaded': 0}
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'status': result['status'], 'output': str(args.output), 'CPU_resources': result['CPU_resources']}))


if __name__ == '__main__':
    main()
