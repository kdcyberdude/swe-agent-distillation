"""Two actual93 kernel configs on current actor hidden-row stress fixtures."""
import ast
import hashlib
import json
import os
from pathlib import Path
import time
import traceback
from types import FunctionType

import actor_compiled_qknorm_rope_cuda_v1 as frozen

ROOT = frozen.ROOT
IDENT = 'ACTORRMSLAUNCHCONFIGPROBEV1'
UNIT = 'grpo-lab-actorrmslaunchconfigprobev1.service'
OUT = ROOT / 'grpo_workstation_lab/experiments' / IDENT
SOURCE_SHA = 'da8d2275f16b68764cc78386a57cd31d5aa53c9492475b1bf5f9e4900e81999b'
CONFIGS = (
    {'label': 'historical93', 'XBLOCK': 2, 'R0_BLOCK': 256, 'num_warps': 4, 'num_stages': 1, 'num_ctas': 1},
    {'label': 'new_base16', 'XBLOCK': 64, 'R0_BLOCK': 64, 'num_warps': 16, 'num_stages': 1, 'num_ctas': 1},
)
INPUT_SCOPE = 'current_actual_actor_final_hidden_reshaped256_repeated_as_mechanism_stress_not_QKV_preinput'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(value, message):
    if not value:
        raise ValueError(message)


def function_body(path):
    tree = ast.parse(Path(path).read_text())
    return next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'triton_red_fused_1')


def preflight(manifest):
    require(manifest['id'] == IDENT and manifest['optimizer_steps'] == 0
        and manifest['optimizer_admission'] is False and manifest['policy_numerical_qualified'] is False
        and manifest['input_scope'] == INPUT_SCOPE and manifest['kernel_configs'] == list(CONFIGS),
        'exact two-config mechanism-only manifest required')
    request = manifest['resource_request']
    require(request['physical_gpu_indices'] == [0, 1, 5] and request['docker_slots'] == 0
        and request['cpu_threads'] == 6 and request['host_ram_peak_gib_estimate'] == 6
        and request['host_ram_reserve_gib'] == 2 and request['timeout_seconds'] == 180
        and request['timeout_stop_seconds'] == 30 and request['per_gpu_peak_vram_gib_estimate'] == 1,
        'bounded three5090 CPU/RAM/GPU/time request required')
    actual = [ROOT / item for item in manifest['actual_kernel_sources']]
    require(len(actual) == 2 and all(sha(path) == SOURCE_SHA for path in actual),
        'both actual93 and newbase16 identical source bytes required')
    copied = function_body(Path(__file__).with_name('actual_actor_rms_launch_config_probe_v1_kernel.py'))
    for path in actual:
        original = function_body(path)
        require(ast.dump(original.args) == ast.dump(copied.args)
            and ast.dump(ast.Module(body=original.body, type_ignores=[]))
                == ast.dump(ast.Module(body=copied.body, type_ignores=[])),
            'literal actual fused reduction body differs')
    require(len(manifest['hidden_inputs']) == 2
        and [item['action_index'] for item in manifest['hidden_inputs']] == [121, 182],
        'two frozen current actual actor rows required')
    for item in manifest['hidden_inputs']:
        record = json.loads((ROOT / item['record']).read_text())
        require(sha(ROOT / item['record']) == item['record_sha256']
            and sha(ROOT / item['hidden']) == item['hidden_sha256']
            and record['hidden_row_sha256'] == item['hidden_sha256']
            and Path(record['hidden_row_path']) == ROOT / item['hidden']
            and record['status'] == 'actual_committed_actor_sample_captured'
            and record['actual_head_input_dtype'] == 'torch.bfloat16'
            and record['prefix_ids_sha256'] == item['prefix_ids_sha256'],
            'actual current hidden-row receipt/hash binding differs')
    return manifest


def load_stress_input(item):
    import torch
    hidden = torch.load(ROOT / item['hidden'], map_location='cpu', weights_only=True)['hidden_row']
    require(hidden.shape == (1, 5376) and hidden.dtype == torch.bfloat16
        and hidden.device.type == 'cpu' and torch.isfinite(hidden).all(), 'actual hidden row invalid')
    # Twenty-one real 256-wide slices, repeated deterministically to the source's
    # 32Q/16K/16V packed geometry. This is explicitly not a captured QKV input.
    rows = hidden.reshape(21, 256)
    indices = torch.arange(64) % 21
    return rows[indices].reshape(1, 16384).contiguous()


def gate():
    manifest = FunctionType(frozen.gate.__code__, {**frozen.__dict__,
        'IDENT': IDENT, 'UNIT': UNIT, 'OUT': OUT})()
    return preflight(manifest)


def compare(left, right):
    import torch
    require(torch.isfinite(left).all() and torch.isfinite(right).all(), 'nonfinite actual kernel output')
    delta = (left.float() - right.float()).abs()
    return {'exact_equal': torch.equal(left, right), 'changed_values': int(torch.count_nonzero(delta)),
        'total_values': delta.numel(), 'max_abs': float(delta.max()), 'mean_abs': float(delta.mean())}


def run():
    manifest = gate()
    import torch
    import qat_load_probe as identities
    from learner_suffix_discriminator_v2 import atomic_new_json
    rank = int(os.environ['LOCAL_RANK'])
    expected = [identities.EXPECTED_GPUS[i] for i in (0, 1, 5)]
    assertion = FunctionType(identities.assert_rank_gpu_identity.__code__,
        {**identities.__dict__, 'EXPECTED_GPUS': expected})
    verify = FunctionType(identities.verify_rank_gpu.__code__,
        {**identities.__dict__, 'EXPECTED_GPUS': expected, 'assert_rank_gpu_identity': assertion})
    torch.cuda.set_device(rank)
    identity = verify(rank)
    require(torch.cuda.device_count() == 3
        and manifest['resource_request']['gpu_uuids'] == [row[1] for row in expected], 'actual UUID mapping differs')
    os.environ['TRITON_CACHE_DIR'] = str(OUT / 'cache' / f'rank_{rank}')
    metadata = {'rank': rank, **identity, 'worker_pid': os.getpid(),
        'worker_start_ticks': int(Path('/proc/self/stat').read_text().rsplit(')', 1)[1].split()[19]),
        'invocation_id': os.environ['INVOCATION_ID'], 'manifest_sha256': sha(OUT / 'manifest.json'),
        'source_sha256': manifest['source_sha256'], 'optimizer_steps': 0, 'optimizer_admission': False,
        'model_weights_read': False, 'full_model_loaded': False, 'NCCL_process_group': False,
        'input_scope': INPUT_SCOPE, 'actual_actor_QKV_preinput_available': False,
        'kernel_configs': list(CONFIGS), 'policy_numerical_qualified': False,
        'full_resident_weight_equivalence_verified': False}
    atomic_new_json(OUT / f'rank_{rank}_started.json', metadata)
    started = time.monotonic()
    try:
        import triton
        from actual_actor_rms_launch_config_probe_v1_kernel import triton_red_fused_1
        comparisons, saved = [], []
        with torch.no_grad():
            for item in manifest['hidden_inputs']:
                packed = load_stress_input(item).to(device=rank)
                results, launches = {}, []
                for spec in CONFIGS:
                    qsum = torch.empty(32, device=rank, dtype=torch.float32)
                    ksum = torch.empty(16, device=rank, dtype=torch.float32)
                    vnorm = torch.empty((16, 256), device=rank, dtype=torch.bfloat16)
                    grid = sum(triton.cdiv(n, spec['XBLOCK']) for n in (32, 16, 16))
                    kernel = triton_red_fused_1[(grid,)](packed, qsum, ksum, vnorm, 32, 16, 16,
                        **{key: value for key, value in spec.items() if key != 'label'},
                        enable_fp_fusion=False, launch_pdl=False, enable_reflect_ftz=True)
                    require(kernel.metadata.num_warps == spec['num_warps']
                        and kernel.metadata.num_stages == spec['num_stages']
                        and kernel.metadata.num_ctas == spec['num_ctas'], 'actual compiled launch config differs')
                    launches.append({'label': spec['label'], 'grid': grid, 'compiled_kernel_hash': kernel.hash,
                        'actual_num_warps': kernel.metadata.num_warps, 'actual_num_stages': kernel.metadata.num_stages,
                        'actual_num_ctas': kernel.metadata.num_ctas, 'shared_bytes': kernel.metadata.shared})
                    # Fixed downstream expression exposes BF16 rounding from the
                    # Q/K variance change; it is a proxy, not actual actor RoPE.
                    qproxy = (packed[:, :8192].reshape(32, 256).float()
                        * torch.rsqrt(qsum[:, None] / 256. + 1e-6)).to(torch.bfloat16)
                    kproxy = (packed[:, 8192:12288].reshape(16, 256).float()
                        * torch.rsqrt(ksum[:, None] / 256. + 1e-6)).to(torch.bfloat16)
                    torch.cuda.synchronize(rank)
                    results[spec['label']] = {'Q_square_sum_FP32': qsum.cpu(), 'K_square_sum_FP32': ksum.cpu(),
                        'V_norm_BF16_actual_source': vnorm.cpu(), 'Q_norm_BF16_derived_proxy': qproxy.cpu(),
                        'K_norm_BF16_derived_proxy': kproxy.cpu()}
                    require(time.monotonic() - started < 120, 'bounded mechanism GPU probe time exceeded')
                a, b = (results[spec['label']] for spec in CONFIGS)
                comparisons.append({'action_index': item['action_index'],
                    'same_input_tensor_sha256': hashlib.sha256(packed.cpu().view(torch.uint8).numpy().tobytes()).hexdigest(),
                    'differences': {key: compare(a[key], b[key]) for key in a},
                    'kernel_launches': 2, 'actual_compiled_launches': launches, 'packed_shape': [1, 16384]})
                saved.append({'action_index': item['action_index'], 'outputs': results})
        require(torch.cuda.max_memory_allocated(rank) < 1024**3, 'oneGiB GPU allocation bound exceeded')
        output = OUT / f'rank_{rank}_actual_kernel_outputs.pt'
        with output.open('xb') as stream:
            torch.save({'kind': 'two_actual_launch_config_same_input_outputs', 'input_scope': INPUT_SCOPE,
                'configs': list(CONFIGS), 'records': saved}, stream)
        atomic_new_json(OUT / f'rank_{rank}_result.json', {**metadata,
            'status': 'two_actual_configs_same_current_hidden_stress_input_complete',
            'comparisons': comparisons, 'saved_outputs': {'path': str(output), 'sha256': sha(output)},
            'elapsed_seconds': time.monotonic() - started,
            'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated(rank),
            'whole_policy_or_historical_actor_score_causality_proven': False,
            'scope': 'Only fixed launch config changes on identical actual93 fused source. Real current finalhidden slices form a stress fixture, not actual QKV preinputs. V BF16 is literal source output; Q/K BF16 are explicitly derived fixed no-weight/no-RoPE proxies.'})
    except Exception:
        atomic_new_json(OUT / f'rank_{rank}_failure.json', {**metadata, 'error': traceback.format_exc(limit=40)})
        raise


if __name__ == '__main__':
    run()
