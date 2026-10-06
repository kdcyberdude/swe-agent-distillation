"""Held one-GPU strict8767 global-attention B/C/B component; no model or step."""
from types import FunctionType
import kv_accumulator_determinism_control_v1 as control

previous, shared = control.previous, control.shared
ROOT, LAB = control.ROOT, control.LAB
Path, os, time = previous.Path, previous.os, previous.time
IDENT = 'KVACCUMULATOR8767BCB5090V1'
UNIT = 'grpo-lab-kvaccumulator8767bcb5090v1.service'
OUT = LAB / 'experiments' / IDENT
CONFIG = LAB / 'configs/kv_accumulator8767_BCB_component_v1.json'
ORDER = ('baseline_before', 'candidate', 'baseline_after')
CASE = {**control.CONTRACT['cases'][0], 'length': 8767}
CONTRACT = {**control.CONTRACT, 'cases': [CASE], 'input_seed': 32203,
    'rank0_forced_fallback_check': False, 'normal_mode_control': 'Preserve old2053 control; no normal-mode repeat',
    'measured_order': list(ORDER), 'timed_pairs_per_rank': 0, 'measured_runs_per_rank': 3,
    'raw_byte_SHA_required': True, 'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}
measured = control.measured
RECEIPT = LAB / 'reports/root_current_model_full_hash_and_identity_resume_v3.json'


def preflight(path):
    manifest = shared.read_json(path)
    shared.require(manifest['id'] == IDENT and manifest['unit'] == UNIT
        and manifest['component_contract'] == CONTRACT and manifest['optimizer_steps'] == 0
        and manifest['optimizer_admission'] is False and manifest['full_model_loaded'] is False,
        'Exact strict8767 B/C/B component scope required')
    for relative, digest in manifest['source_sha256'].items():
        shared.require(shared.digest(ROOT / relative) == digest, 'Pinned component source changed: ' + relative)
    shared.require(manifest['model_identity_receipt'] == str(RECEIPT.relative_to(ROOT)), 'Actual third receipt required')
    shared.model_identity(RECEIPT)
    geometry = shared.read_json(shared.BASE / 'config.json')['text_config']
    shared.require((geometry['num_attention_heads'], geometry['num_global_key_value_heads'], geometry['global_head_dim'])
        == (32, 4, 512), 'Original global model dimensions changed')
    req = manifest['resource_request']
    shared.require(req['artifact_root'] == str(OUT) and req['physical_gpu_indices'] == [5]
        and req['gpu_uuids'] == [shared.read_json(LAB / 'inventory/hardware.json')['gpus'][5]['uuid']]
        and req['ports'] == [29809] and req['cpu_threads'] == 2
        and req['host_ram_peak_gib_estimate'] == req['host_ram_reserve_gib'] == 4
        and req['per_gpu_peak_vram_gib_estimate'] == 4 and req['per_gpu_reserve_gib'] == 1
        and req['timeout_seconds'] == 300 and req['timeout_stop_seconds'] == 90
        and req['docker_slots'] == 0 and req['disk_output_quota_gib'] == 2,
        'Exact GPU5/whole8GiB/component4GiB bounds required')
    command = manifest['command']
    entry = command.index(str(ROOT / 'benchmarks/.venv/bin/torchrun'))
    shared.require(command[entry:] == [str(ROOT / 'benchmarks/.venv/bin/torchrun'), '--nnodes=1',
        '--nproc-per-node=1', '--max-restarts=0', '--master-addr=127.0.0.1', '--master-port=29809',
        str(Path(__file__).resolve()), '--manifest', str(OUT / 'manifest.json')]
        and 'CUDA_VISIBLE_DEVICES=5' in command and 'CUBLAS_WORKSPACE_CONFIG=:4096:8' in command,
        'Exact new child argv and strict backend environment required')
    return manifest, None


_gate_code = shared.execution_gate.__code__
shared.require(_gate_code.co_consts.count('0,1,5') == _gate_code.co_consts.count('3') == 1,
    'Original exact admission geometry boundary changed')
_gate_code = _gate_code.replace(co_consts=tuple({'0,1,5': '5', '3': '1'}.get(value, value)
    if isinstance(value, str) else value for value in _gate_code.co_consts))
execution_gate = FunctionType(_gate_code, {**shared.__dict__, **globals()})


def byte_compare(reference, actual):
    row = previous.strict_compare(reference, actual)
    return {**row, 'raw_bytes_exact': shared.tensor_sha(reference) == shared.tensor_sha(actual)}


def require_memory(row, owner):
    shared.require(row['cgroup'] == str(Path('/sys/fs/cgroup') / owner['control_group'].lstrip('/'))
        and row['max_bytes'] == 8 * 2**30 and 0 <= row['current_bytes'] <= row['peak_bytes'] <= 8 * 2**30,
        'Actual whole original owner8GiB bound required')
    return row


def memory_snapshot():
    owner = shared.read_json(OUT / 'parent_owned_v1.json')
    shared.require(Path('/proc/self/cgroup').read_text().strip() == '0::' + owner['control_group']
        and os.environ['INVOCATION_ID'] == owner['invocation_id'], 'Actual admitted component owner changed')
    directory = Path('/sys/fs/cgroup') / owner['control_group'].lstrip('/')
    return require_memory({'cgroup': str(directory), **{key + '_bytes': int((directory / ('memory.' + name)).read_text())
        for key, name in (('current', 'current'), ('peak', 'peak'), ('max', 'max'))}}, owner)


def run_component(path):
    manifest, _ = execution_gate(path)
    import torch
    import qat_load_probe as identities
    import gemma_tiled_efficient_training_v8 as baseline
    import gemma_kv_accumulator_attention_v1 as candidate
    from safetensors.torch import save_file
    shared.require(os.environ.get('CUBLAS_WORKSPACE_CONFIG') == ':4096:8'
        and int(os.environ['LOCAL_RANK']) == 0 and torch.cuda.device_count() == 1,
        'One actual GPU5 strict COMMON rank required')
    torch.cuda.set_device(0); device = torch.device('cuda', 0)
    expected = (identities.EXPECTED_GPUS[5],)
    assertion = FunctionType(identities.assert_rank_gpu_identity.__code__, {**identities.__dict__, 'EXPECTED_GPUS': expected})
    identity = FunctionType(identities.verify_rank_gpu.__code__, {**identities.__dict__, 'EXPECTED_GPUS': expected,
        'assert_rank_gpu_identity': assertion})(0)
    row = {**identity, 'rank': 0, 'worker_pid': os.getpid(), 'worker_start_ticks':
        int(Path('/proc/self/stat').read_text().rsplit(')', 1)[1].split()[19]),
        'invocation_id': os.environ['INVOCATION_ID'], 'source_sha256': manifest['source_sha256'],
        'manifest_sha256': shared.digest(path), 'case': CASE, 'contract': CONTRACT, 'optimizer_steps': 0}
    shared.new_json(OUT / 'rank_0_started.json', row)
    try:
        shared.require(candidate._KVAccumulatedBackward.forward is baseline._ReleasedInputsBackward.forward
            and baseline.QUERY_CHUNK == candidate.QUERY_CHUNK == 1024
            and candidate.MAX_ACCUMULATOR_BYTES == 128 * 2**20 and candidate.GPU_RESERVE_BYTES == 512 * 2**20,
            'Original forward/kernel/accumulator reserve changed')
        warm = {**CASE, 'length': 33}; values, dy = previous.inputs(warm, 32100)
        for backend in (baseline, candidate):
            actual, timing = measured(backend, warm, values, dy, device)
            shared.require(max(timing['peak_allocated_bytes'], timing['peak_reserved_bytes']) <= 4 * 2**30,
                'Actual warmup GPU peak exceeded4GiB')
            del actual
        del values, dy
        memory_snapshot()
        values, dy = previous.inputs(CASE, CONTRACT['input_seed'])
        hashes = {name: shared.tensor_sha(value) for name, value in zip(('Q', 'K', 'V', 'upstream'), (*values, dy))}
        saved, runs = {}, {}
        for name, backend in zip(ORDER, (baseline, candidate, baseline)):
            shared.require(hashes == {label: shared.tensor_sha(value) for label, value in
                zip(('Q', 'K', 'V', 'upstream'), (*values, dy))}, 'Actual shared inputs/cotangent changed')
            actual, timing = measured(backend, CASE, values, dy, device)
            shared.require(max(timing['peak_allocated_bytes'], timing['peak_reserved_bytes']) <= 4 * 2**30,
                'Actual component GPU peak exceeded4GiB')
            saved[name] = {label: value.detach().cpu().contiguous() for label, value in
                zip(('forward', 'dQ', 'dK', 'dV'), actual)}
            del actual
            shapes = {'forward': (1, 8767, 32, 512), 'dQ': (1, 32, 8767, 512),
                'dK': (1, 4, 8767, 512), 'dV': (1, 4, 8767, 512)}
            shared.require(set(saved[name]) == set(shapes) and all(value.dtype == torch.bfloat16
                and tuple(value.shape) == shapes[label] for label, value in saved[name].items()),
                'Actual full8767 FW/dQ/dK/dV geometry and BF16 required')
            target = OUT / (name + '.safetensors'); shared.require(not target.exists(), 'Create-only raw results required')
            save_file(saved[name], str(target))
            runs[name] = {'timing': timing, 'actual_owned_memory': memory_snapshot(),
                'raw_tensors': {'path': str(target), 'sha256': shared.digest(target)},
                'tensor_sha256': {key: shared.tensor_sha(value) for key, value in saved[name].items()}}
            if name == 'candidate': runs[name]['readout'] = candidate.backward_readout()
            shared.new_json(OUT / (name + '_phase.json'), {**row, 'phase': name, 'input_sha256': hashes, **runs[name]})
        checks = {name: {label: byte_compare(saved['baseline_before'][label], actual)
            for label, actual in saved[name].items()} for name in ('candidate', 'baseline_after')}
        traffic = previous.transfer_model(CASE); readout = runs['candidate']['readout']
        passed = all(test['exact_equal'] and test['raw_bytes_exact'] for pair in checks.values() for test in pair.values())
        passed = passed and readout['mode'] == 'kv_block_accumulation' and readout['kv_flushes'] == 8 \
            and readout['kv_flush_bytes'] == traffic['candidate_expected_KV_D2H_bytes'] \
            and readout['accumulator_bytes'] == traffic['largest_accumulator_bytes']
        shared.require(max(torch.cuda.max_memory_allocated(device), torch.cuda.max_memory_reserved(device)) <= 4 * 2**30,
            'Actual result-inspection GPU peak exceeded4GiB')
        shared.new_json(OUT / 'rank_0_result.json', {**row, 'status': 'strict_component_pass' if passed else 'strict_component_failed',
            'strict_component_pass': passed, 'input_sha256': hashes, 'runs': runs, 'checks': checks,
            'actual_peak_including_result_inspection_bytes': torch.cuda.max_memory_allocated(device),
            'actual_owned_memory': memory_snapshot(), 'KV_transfer_model': traffic,
            'whole_model_or_policy_qualified': False, 'end_to_end_50_percent_less_elapsed_verified': False})
    except Exception:
        shared.new_json(OUT / 'rank_0_failed.json', {**row, 'traceback': previous.traceback.format_exc()})
        raise


# Keep the actual strict-mode setup and finally-restoration code unchanged.
run = FunctionType(control.run.__code__, {**control.__dict__, '_run': run_component})

if __name__ == '__main__':
    parser = previous.argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True); run(parser.parse_args().manifest)
