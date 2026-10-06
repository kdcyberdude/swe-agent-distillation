"""Root-admitted native Marlin cache/geometry checks on saved learner rows."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import traceback
from types import FunctionType

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / 'grpo_workstation_lab'
BASE = ROOT / 'models/gemma-4-31b-it-qat-w4a16-ct'
IDENT = 'MARLINCACHEDISCRIMINATOR5090V1'
UNIT = 'grpo-lab-marlincachediscriminator5090v1.service'
OUT = LAB / 'experiments' / IDENT
LAYERS = (0, 5, 59)
COUNTS = (1, 8, 128, 1024)
STAGES = ('cold', 'warm', 'GPU_evicted', 'other_layer_then_return')
CONTRACT = {'layers': list(LAYERS), 'row_counts': list(COUNTS), 'stages': list(STAGES),
    'cache_versions': ['v1', 'v4'], 'group_size': 32, 'num_bits': 4,
    'activation_dtype': 'bfloat16', 'scale_dtype': 'bfloat16',
    'use_fp32_reduce': True, 'use_atomic_add': False, 'optimizer_steps': 0,
    'full_model_loaded': False, 'policy_numerical_qualified': False,
    'input_scope': 'Saved genuine learner norm outputs from segment 0/13; actor intermediate tensors unavailable',
    'within_same_M_exact_equality_required': True,
    'cross_M_differences_observed_separately': True}


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024**2), b''):
            value.update(chunk)
    return value.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def new_json(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write('\n')


def tensor_sha(value):
    import torch
    return hashlib.sha256(value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def compare(left, right):
    import torch
    require(left.shape == right.shape and left.dtype == right.dtype, 'Comparison shape/dtype differs')
    delta = (left.float() - right.float()).abs()
    require(bool(torch.isfinite(delta).all()), 'Nonfinite native component output')
    return {'exact_equal': torch.equal(left, right), 'changed_values': int(delta.count_nonzero()),
        'max_abs': float(delta.max()), 'mean_abs': float(delta.mean())}


def model_identity(receipt_path):
    receipt = read_json(receipt_path)
    stat = (BASE / 'model.safetensors').stat()
    actual = {'device': stat.st_dev, 'inode': stat.st_ino, 'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns}
    require(receipt['status'] == 'pass' and receipt['sha256'] ==
        '1b9b1d622a93f02c0d33f98e502f233b5d707443af6ddc464ed0bf5498506c20'
        and Path(receipt['model_path']).resolve() == BASE / 'model.safetensors'
        and receipt['current_file_identity'] == actual
        and receipt['boot_id'] == Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
        'Fresh root full-model hash/stat/boot receipt differs')
    return actual


def fused_spec(native, layer, kind):
    header = native.checkpoint_header(BASE / 'model.safetensors')
    prefix = f'model.language_model.layers.{layer}.'
    stems = tuple(prefix + name for name in (('self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj')
        if kind == 'qkv' else ('mlp.gate_proj', 'mlp.up_proj')))
    if kind == 'qkv' and stems[2] + '.weight_packed' not in header:
        stems = (*stems[:2], stems[1])
    n = sum(header[stem + '.weight_packed']['shape'][0] for stem in stems)
    spec = native.make_native_marlin_spec(BASE, stems[0], (n, 5376))
    spec.update(group_stems=stems, group_shape=(n, 5376), output_slice=(0, n))
    return spec


def preflight(path):
    manifest = read_json(path)
    require(manifest['id'] == IDENT and manifest['unit'] == UNIT
        and manifest['component_contract'] == CONTRACT, 'Exact cache/geometry discriminator required')
    req = manifest['resource_request']
    require(req['physical_gpu_indices'] == [0, 1, 5] and req['cpu_threads'] == 6
        and req['host_ram_peak_gib_estimate'] + req['host_ram_reserve_gib'] == 12
        and req['docker_slots'] == 0 and req['timeout_seconds'] == 600
        and req['timeout_stop_seconds'] == 90 and req['artifact_root'] == str(OUT),
        'Exact bounded three5090 resource request required')
    for relative, expected in manifest['source_sha256'].items():
        require(digest(ROOT / relative) == expected, 'Pinned source changed: ' + relative)
    model_identity(ROOT / manifest['model_identity_receipt'])
    selection = read_json(ROOT / manifest['input_selection'])
    require(selection['status'] == 'CPU_saved_learner_rows_selected'
        and selection['actor_input_tensors_captured'] is False
        and selection['norm_rows_artifact_sha256'] == digest(ROOT / manifest['norm_rows_artifact'])
        and selection['selected_tensor_artifact_sha256'] == digest(ROOT / manifest['selected_tensor_artifact'])
        and len(selection['groups']) == 6, 'Exact saved input selection required')
    return manifest, selection


def execution_gate(path):
    manifest, selection = preflight(path)
    require(Path(path).resolve() == OUT / 'manifest.json'
        and os.environ.get('QAT_LAB_GPU_LEASE') == '1'
        and os.environ.get('CUDA_VISIBLE_DEVICES') == '0,1,5'
        and os.environ.get('CUDA_DEVICE_ORDER') == 'PCI_BUS_ID'
        and os.environ.get('WORLD_SIZE') == '3', 'Root-owned exact GPU lease required')
    admission = read_json(OUT / 'parent_admission_v1.json')
    require(admission['root_authorized_once'] is True
        and admission['manifest_sha256'] == digest(path), 'Root admission differs')
    deadline = time.monotonic() + 30
    while not (OUT / 'parent_owned_v1.json').exists() and time.monotonic() < deadline:
        time.sleep(.1)
    import qat_bf16_context32k_backward_v5 as controls
    owner = read_json(OUT / 'parent_owned_v1.json')
    FunctionType(controls.original_owner_gate.__code__,
        {**controls.__dict__, 'UNIT': UNIT, 'RUN_ID': IDENT})(manifest, owner)
    return manifest, selection


def geometry_inputs(rows, count):
    """Identical real rows occupy initial positions; remaining positions repeat them."""
    if count == 1:
        return [row.reshape(1, 1, -1) for row in rows]
    indices = list(range(count))
    return [rows[[i % len(rows) for i in indices]].reshape(1, count, -1).contiguous()]


def projection_run(native, rows, spec, device):
    outputs = {}
    for count in COUNTS:
        pieces = []
        for inputs in geometry_inputs(rows, count):
            value = native._native_forward(inputs.to(device), spec)
            pieces.append(value[0, :min(len(rows), count)].cpu())
            del value
        outputs[str(count)] = __import__('torch').cat(pieces)
    return outputs


def prepared_hashes(native, spec, device):
    q, scales = native._native_prepared(spec, device)
    return {'q': tensor_sha(q), 'scales': tensor_sha(scales),
        'q_shape': list(q.shape), 'scale_shape': list(scales.shape)}


def run(path):
    manifest, selection = execution_gate(path)
    import torch
    import qat_load_probe as identities
    import qat_actor_native_marlin_linear_v1 as v1
    import qat_actor_native_marlin_linear_v4 as v4
    rank = int(os.environ['LOCAL_RANK'])
    require(rank in range(3) and torch.cuda.device_count() == 3, 'Exactly three independent ranks required')
    torch.cuda.set_device(rank)
    expected = tuple(identities.EXPECTED_GPUS[i] for i in (0, 1, 5))
    assertion = FunctionType(identities.assert_rank_gpu_identity.__code__, {**identities.__dict__, 'EXPECTED_GPUS': expected})
    identity = FunctionType(identities.verify_rank_gpu.__code__,
        {**identities.__dict__, 'EXPECTED_GPUS': expected, 'assert_rank_gpu_identity': assertion})(rank)
    metadata = {'rank': rank, 'layer': LAYERS[rank], **identity, 'worker_pid': os.getpid(),
        'worker_start_ticks': int(Path('/proc/self/stat').read_text().rsplit(')', 1)[1].split()[19]),
        'invocation_id': os.environ['INVOCATION_ID'], 'source_sha256': manifest['source_sha256'],
        'component_contract': CONTRACT, 'optimizer_steps': 0, 'policy_numerical_qualified': False}
    new_json(OUT / f'rank_{rank}_started.json', metadata)
    started = time.monotonic()
    saved, checks = {}, {}
    device = torch.device('cuda', rank)
    try:
        source = torch.load(ROOT / manifest['selected_tensor_artifact'], map_location='cpu', weights_only=True)
        with torch.no_grad():
            for kind in ('qkv', 'gate_up'):
                key = f'{LAYERS[rank]}.{kind}'
                rows = source['groups'][key]
                require(rows.dtype == torch.bfloat16 and rows.ndim == 2 and rows.shape[1] == 5376
                    and 1 <= len(rows) <= 4, 'Exact selected real BF16 rows required')
                group = next(row for row in selection['groups'] if row['key'] == key)
                require(tensor_sha(rows) == group['selected_tensor_sha256'], 'Saved selected rows changed')
                saved[key], checks[key] = {}, {}
                for name, native in (('v1', v1), ('v4', v4)):
                    native.clear_native_marlin_caches()
                    spec = fused_spec(native, LAYERS[rank], kind)
                    other = fused_spec(native, 1 if LAYERS[rank] == 0 else LAYERS[rank] - 1, kind)
                    stages, packed = {}, {}
                    for stage in STAGES:
                        if stage == 'GPU_evicted':
                            native.clear_native_marlin_gpu_cache()
                        elif stage == 'other_layer_then_return':
                            native._native_prepared(other, device)
                        before = prepared_hashes(native, spec, device)
                        stages[stage] = projection_run(native, rows, spec, device)
                        after = prepared_hashes(native, spec, device)
                        require(before == after, 'Prepared native weights changed during projection')
                        packed[stage] = before
                    saved[key][name] = stages
                    same_M = {stage: {str(count): compare(stages[stage][str(count)], stages['cold'][str(count)])
                        for count in COUNTS} for stage in STAGES[1:]}
                    cross_M = {stage: {str(count): compare(stages[stage][str(count)], stages[stage]['1'])
                        for count in COUNTS[1:]} for stage in STAGES}
                    checks[key][name] = {'prepared_hashes': packed, 'cache_readout': native.cache_readout(),
                        'same_M_lifecycle': same_M, 'cross_M_geometry': cross_M,
                        'prepared_weights_identical_all_stages': len({json.dumps(v, sort_keys=True) for v in packed.values()}) == 1}
                    native.clear_native_marlin_caches()
                checks[key]['v1_vs_v4_same_M'] = {stage: {str(count): compare(
                    saved[key]['v1'][stage][str(count)], saved[key]['v4'][stage][str(count)])
                    for count in COUNTS} for stage in STAGES}
                checks[key]['v1_vs_v4_prepared_weights_identical'] = (
                    checks[key]['v1']['prepared_hashes'] == checks[key]['v4']['prepared_hashes'])
                new_json(OUT / f'rank_{rank}_{kind}_completed.json', checks[key])
        tensors = OUT / f'rank_{rank}_selected_output_rows.pt'
        with tensors.open('xb') as stream:
            torch.save({'groups': saved}, stream)
        equal = all(
            group['v1_vs_v4_prepared_weights_identical']
            and all(value['exact_equal'] for stage in group['v1_vs_v4_same_M'].values() for value in stage.values())
            and all(group[name]['prepared_weights_identical_all_stages']
                and all(value['exact_equal'] for stage in group[name]['same_M_lifecycle'].values() for value in stage.values())
                for name in ('v1', 'v4')) for group in checks.values())
        new_json(OUT / f'rank_{rank}_result.json', {**metadata,
            'status': 'native_cache_geometry_component_complete', 'checks': checks,
            'within_same_M_cache_versions_and_lifecycles_exact': equal,
            'artifact_sha256': digest(tensors), 'elapsed_seconds': time.monotonic() - started,
            'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated(rank),
            'next_if_all_exact': 'Capture first actor/learner intermediate divergence on one exact prompt; no policy admission from this component'})
    except BaseException:
        new_json(OUT / f'rank_{rank}_failure.json', {**metadata, 'error': traceback.format_exc(limit=30)})
        raise
    finally:
        v1.clear_native_marlin_caches()
        v4.clear_native_marlin_caches()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--preflight-only', action='store_true')
    args = parser.parse_args()
    if args.preflight_only:
        preflight(args.manifest)
    else:
        run(args.manifest)
