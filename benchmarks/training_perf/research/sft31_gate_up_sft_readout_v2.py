"""CPU-only fresh six-rank short SFT pair readout; no quality promotion."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import threading
import time

ROOT = Path(__file__).resolve().parents[3]
SFT = ROOT / 'benchmarks/training_perf/sft.py'
ENTRY = Path(__file__).with_name('sft31_gate_up_sft_entry_v2.py')
DRAFT = Path(__file__).with_name('sft31-gate-up-output-reuse-v1.draft.py')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def require(condition, name):
    if not condition:
        raise ValueError(name)


def completed(job, mode):
    result = json.loads((job / 'worker/result.json').read_text())
    receipt = json.loads((job / 'receipt.json').read_text())
    launch = json.loads((job / 'launch.json').read_text())
    manifest = json.loads((job / 'job.json').read_text())
    require(receipt['exit_code'] == 0 and not receipt['timed_out'] and receipt['reason'] == 'completed', 'Clean parent completion')
    require(manifest['kind'] == 'performance' and manifest['gpus'] == launch['gpus'] == receipt['gpus'] == list(range(6)), 'Exclusive six-GPU scope')
    require(result['world_size'] == 6 and result['model'] == '31b' and len(result['aggregate']) == 1 and len(result['per_rank']) == 6, 'Six ranks / one measured update')
    require(result['gate_up_output_reuse']['mode'] == mode and not result['trajectory'] and not result['full_adapter_export'] and not result['diagnostic_timing'] and 'heldout_quality' not in result and result['profiled_repetition'] is None, 'Declared unprofiled short reset protocol')
    require(result['precision'] == 'QAT W4 forward/BF16 VJP' and result['softmax'] == 'torch' and result['attention'] == 'eager' and result['activation_storage'] == 'cpu' and result['checkpoint_cache'] == 'none' and result['native_prepared_cache'] == 'gpu_only' and result['native_host_input_cache'] == 'layer', 'Unchanged arithmetic/cache cohort')
    require(launch['source_sha256'] == manifest['source_sha256'], 'Admitted/launch source pins')
    require(manifest['source_sha256'][str(SFT)] == result['source_sha256']
            and manifest['source_sha256'][str(ENTRY)] == result['gate_up_output_reuse']['entry_sha256']
            and manifest['source_sha256'][str(DRAFT)] == result['gate_up_output_reuse']['native_draft_sha256'], 'Executed SFT/entry/draft provenance')
    for digest in set(manifest['source_sha256'].values()):
        require(sha(job / 'sources' / digest) == digest, 'Archived source ' + digest)
    original = json.loads((job / 'worker/result.sft-original.json').read_text())
    require(original['aggregate'] == result['aggregate'] and original['measured_loop'] == result['measured_loop'], 'Original measured speed/energy preserved')
    for rank, report in enumerate(result['per_rank']):
        require(report['rank'] == rank and len(report['rows']) == 2, 'Rank row coverage')
        entry = json.loads((job / f'worker/gate-up-entry-rank{rank}.json').read_text())
        closed = json.loads((job / f'worker/gate-up-completed-rank{rank}.json').read_text())
        require(entry['mode'] == closed['mode'] == mode and entry['norm_clear_alias_exact'] and entry['factory_selector_alias_exact'] and entry['selected_before_native_use'] and closed['NCCL_destroyed'], 'Canonical admission / clean NCCL closure')
        require(entry['entry_sha256'] == closed['entry_sha256'] == result['gate_up_output_reuse']['entry_sha256'], 'Wrapper identity')
        require(entry['executed_native_sha256'] == result['gate_up_output_reuse']['native_draft_sha256']
                and all(manifest['source_sha256'].get(k) == v for k, v in entry['source_sha256'].items()), 'Actual pre-use source identities')
        require(closed['final_cache']['GPU_gate_up_output_bytes'] == 0
                and closed['final_cache']['GPU_gate_up_output_peak_bytes'] <= 88080384
                and closed['final_cache']['CPU_prepared_bytes'] == 0, 'Final cache closure')
        for repetition, row in enumerate(report['rows']):
            require(row['repetition'] == repetition and row['warmup'] == (repetition == 0) and not row['profiled'] and row['optimizer_step'] == 1, 'One reset optimizer step')
            require(math.isfinite(row['global_loss_contribution']) and math.isfinite(row['adapter_grad_norm']) and row['adapter_grad_norm'] > 0, 'Finite/nonzero loss and gradient diagnostics')
            cache = row['native_prepared_cache_observation']
            require(cache['CPU_prepared_bytes'] == cache['CPU_peak_prepared_bytes'] == cache['CPU_projection_entries'] == 0 and not cache['CPU_prepared_mirror_enabled'] and cache['no_CPU_mirror_device_index'] == rank, 'Zero prepared CPU mirrors / one device per rank')
            require(cache['CPU_input_layout_cache_enabled'] and 0 <= cache['CPU_input_peak_layout_bytes'] <= 306561024 and 0 <= cache['GPU_peak_layer_bytes'] <= 306561024, 'Original cache limits')
            require(cache['GPU_gate_up_output_reuse_enabled'] == (mode == 'gate_up') and cache['GPU_gate_up_output_bytes'] == 0 and cache['GPU_gate_up_output_peak_bytes'] <= 88080384, 'Default off / bounded consumed cell')
            phases = ['forward_seconds', 'backward_seconds', 'gradient_validation_clip_seconds', 'optimizer_seconds', 'final_sync_wait_seconds']
            require(all(math.isfinite(row[k]) and row[k] >= 0 for k in phases) and math.isclose(sum(row[k] for k in phases), row['step_seconds'], rel_tol=1e-12), 'Measured phase sum')
        if mode == 'gate_up':
            require(report['arithmetic']['executed_covered_matrix_flops'] is None and report['arithmetic']['observed_native_group_gemm_calls'] is None and report['arithmetic']['observed_matrix_flops_by_phase'] is None, 'Reuse-aware executed-work coverage remains unmeasured')
    return result, manifest, launch


def compare(control_job, candidate_job):
    import torch
    from safetensors import safe_open
    torch.set_num_threads(2)
    control, cjob, claunch = completed(control_job, 'none')
    candidate, pjob, plaunch = completed(candidate_job, 'gate_up')
    require(cjob['source_sha256'] == pjob['source_sha256'] and claunch['uuids'] == plaunch['uuids'] == control['uuids'] == candidate['uuids'], 'Fresh source-pinned same hardware pair')
    for k in ('inputs_sha256', 'source_sha256', 'model_config_sha256', 'checkpoint_header_sha256', 'checkpoint_bytes', 'example_order', 'lora_rank', 'lora_alpha', 'torch', 'transformers'):
        require(control[k] == candidate[k], 'Pair invariant ' + k)
    ranks = []
    for rank, (a, b) in enumerate(zip(control['per_rank'], candidate['per_rank'])):
        require(a['initial_adapter_sha256'] == b['initial_adapter_sha256'] and a['parameter_names'] == b['parameter_names'], 'Common initial adapters and named gradient layout')
        ca, cb = a['rows'][1], b['rows'][1]
        require(ca['input_tokens'] == cb['input_tokens'] and ca['target_tokens'] == cb['target_tokens'], 'Common rank token cohort')
        counters = []
        for repetition in (0, 1):
            ac = a['rows'][repetition]['native_prepared_cache_observation']
            bc = b['rows'][repetition]['native_prepared_cache_observation']
            require(ac['GPU_gate_up_output_hits'] == 0 and bc['GPU_gate_up_output_hits'] > 0 and ac['native_forward_calls'] - bc['native_forward_calls'] == bc['GPU_gate_up_output_hits'], 'Actual native calls eliminated equal candidate hits')
            counters.append({'repetition': repetition, 'control_native_calls': ac['native_forward_calls'], 'candidate_native_calls': bc['native_forward_calls'], 'candidate_hits': bc['GPU_gate_up_output_hits']})
        tensors = []
        with safe_open(control_job / f'worker/rank{rank}.gradients.safetensors', framework='pt', device='cpu') as af, safe_open(candidate_job / f'worker/rank{rank}.gradients.safetensors', framework='pt', device='cpu') as bf:
            require(af.keys() == bf.keys(), 'Gradient names match')
            ah, bh = hashlib.sha256(), hashlib.sha256()
            for index, name in enumerate(a['parameter_names']):
                key = f'parameter_{index}'
                x, y = af.get_tensor(key), bf.get_tensor(key)
                require(x.shape == y.shape and x.dtype == y.dtype and torch.isfinite(x).all() and torch.isfinite(y).all(), 'Finite same-layout named gradients')
                for h, t in ((ah, x), (bh, y)):
                    h.update(memoryview(t.contiguous().view(torch.uint8).numpy()).cast('B'))
                if 'lora_A' in name:
                    require(torch.count_nonzero(x) == torch.count_nonzero(y) == 0, 'First reset-update zero B implies zero A gradient')
                xd, yd = x.double(), y.double()
                error = yd - xd
                refnorm, errnorm = float(xd.norm()), float(error.norm())
                ynorm = float(yd.norm())
                tensors.append({'name': name, 'shape': list(x.shape), 'byte_exact': torch.equal(x.view(torch.uint8), y.view(torch.uint8)), 'unequal_elements': int((x != y).sum()), 'max_abs': float(error.abs().max()) if x.numel() else 0., 'error_RMS': float(error.square().mean().sqrt()) if x.numel() else 0., 'reference_RMS': float(xd.square().mean().sqrt()) if x.numel() else 0., 'relative_l2': errnorm / refnorm if refnorm else (0. if not errnorm else None), 'cosine': float((xd * yd).sum()) / refnorm / ynorm if refnorm and ynorm else (1. if not refnorm and not ynorm else None)})
            require(ah.hexdigest() == ca['gradient_sha256'] and bh.hexdigest() == cb['gradient_sha256'], 'Raw preclip gradient arrays match retained row digests')
        ranks.append({'rank': rank, 'loss_difference': cb['global_loss_contribution'] - ca['global_loss_contribution'], 'gradient_norm_difference': cb['adapter_grad_norm'] - ca['adapter_grad_norm'], 'control_row': ca, 'candidate_row': cb, 'cumulative_native_counters': counters, 'named_gradient_diagnostics': tensors})
    c, p = control['aggregate'][0], candidate['aggregate'][0]
    return {'status': 'completed_short_pair', 'scope': 'One warmup/one fixed reset31B update, fresh six-rank groups, same wrapper/draft/input/math, different ownership flag only.', 'per_rank': ranks, 'all_named_gradients_byte_exact': all(t['byte_exact'] for r in ranks for t in r['named_gradient_diagnostics']), 'loss_difference': p['loss'] - c['loss'], 'control_aggregate': c, 'candidate_aggregate': p, 'step_time_reduction_pct': 100 * (1 - p['step_seconds'] / c['step_seconds']), 'step_speed_increase_pct': 100 * (c['step_seconds'] / p['step_seconds'] - 1), 'board_energy_reduction_pct': 100 * (1 - p['joules'] / c['joules']) if c['joules'] and p['joules'] else None, 'control_measured_loop': control['measured_loop'], 'candidate_measured_loop': candidate['measured_loop'], 'training_quality': 'unmeasured', 'repeatability': 'one fresh pair only', 'precision': 'Ownership-only exact numerical regression diagnostic, not a high precision reference or training-quality judgment', 'six_GPU_training_DRAM_bytes': None, 'GPU_calls': 0, 'evidence_sha256': {str(path): sha(path) for job in (control_job, candidate_job) for path in [job / 'receipt.json', job / 'launch.json', job / 'job.json', *sorted((job / 'worker').glob('*.json')), *sorted((job / 'worker').glob('*.safetensors'))]}}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--control', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    os.sched_setaffinity(0, {28, 29})
    began = time.monotonic()
    def guard():
        while True:
            if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 > 2 * 2**30 or time.monotonic() - began > 110:
                os._exit(86)
            time.sleep(.05)
    threading.Thread(target=guard, daemon=True).start()
    result = compare(args.control.resolve(), args.candidate.resolve())
    result['reader_sha256'] = sha(__file__)
    result['CPU_RSS_peak_bytes'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    result['readout_wall_seconds'] = time.monotonic() - began
    with args.output.open('x') as f:
        json.dump(result, f, indent=2); f.write('\n')
    print(json.dumps({k: result[k] for k in ('status', 'all_named_gradients_byte_exact', 'loss_difference', 'step_time_reduction_pct', 'readout_wall_seconds')}))
