"""Offline actual-operand FP64 readout; no CUDA contexts or training claims."""
import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
from pathlib import Path
import resource
import sys
import time


def read(path):
    return json.loads(path.read_text())


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024**2), b''):
            h.update(block)
    return h.hexdigest()


def require(value, message):
    if not value:
        raise ValueError(message)


def metrics(candidate, reference):
    import torch
    require(candidate.shape == reference.shape and torch.isfinite(candidate).all()
        and torch.isfinite(reference).all(), 'Operand identity/nonfinite failure')
    a, b = candidate.double().reshape(-1), reference.double().reshape(-1)
    na, nb = a.norm().item(), b.norm().item()
    require(na > 0 and nb > 0, 'Zero operand/gradient')
    delta = a - b; maximum = delta.abs().max().item(); rms = nb / math.sqrt(b.numel())
    return {'relative_l2': delta.norm().item() / nb, 'cosine': a.dot(b).item() / (na * nb),
        'max_abs': maximum, 'reference_rms': rms, 'max_error_over_reference_rms': maximum / rms,
        'unequal_elements': int(candidate.ne(reference).sum()),
        'raw_bytes_exact': torch.equal(candidate.view(torch.uint8), reference.view(torch.uint8))
            if candidate.dtype == reference.dtype else None}


def guard(start):
    require(time.monotonic() - start < 110, 'Bounded110-second CPU readout deadline')
    require(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 <= 4 * 1024**3, 'CPU readout exceeded4GiB')


def run(job):
    start = time.monotonic()
    require((job / 'receipt.json').exists(), 'Trace has no terminal receipt')
    receipt, launch, manifest = [read(job / name) for name in ('receipt.json', 'launch.json', 'job.json')]
    require(receipt['exit_code'] == 0 and receipt['reason'] == 'completed' and not receipt['timed_out']
        and not receipt.get('resource_violation'), 'Trace failed; no actual numerical reference admission')
    require(launch['gpus'] == list(range(6)) and len(launch['cores']) <= 18, 'Trace allocation changed')
    worker = job / 'worker'; plan, completion = [read(worker / name) for name in ('plan.json', 'trace-completion.json')]
    require(completion['peak_summed_native_rss_bytes'] <= 48 * 1024**3
        and all(v <= 8192 for v in completion['peak_board_increment_mib'].values()), 'Trace resource violation')
    evidence = {str(job / name): sha(job / name) for name in ('job.json', 'launch.json', 'receipt.json')}
    for original, digest in manifest['source_sha256'].items():
        path = job / 'sources' / digest
        require(path.is_file() and sha(path) == digest, 'Archived trace source mismatch: ' + original)
        evidence[str(path)] = digest
    for path in worker.rglob('*.json'):
        evidence[str(path)] = sha(path)
    import torch
    from safetensors.torch import load_file
    torch.set_num_threads(4); torch.set_num_interop_threads(1)
    require(not torch.cuda.is_initialized(), 'Offline reader initialized CUDA')
    ranks, global_pre, own_fp64 = [], {'control': {}, 'candidate': {}}, {'control': {}, 'candidate': {}}
    selected = None
    for rank in range(6):
        guard(start)
        paths = [worker / mode / f'rank{rank}.trace.safetensors' for mode in ('control', 'candidate')]
        records = [read(worker / mode / f'rank{rank}.result.json') for mode in ('control', 'candidate')]
        for mode, record, path in zip(('control', 'candidate'), records, paths):
            require(record['rank'] == rank and record['mode'] == mode and record['case'] == 1
                and record['tokens'] == plan['case']['tokens_per_rank'][rank], 'Actual fixture changed')
            require(record['array_sha256'] == sha(path), 'Actual operand arrays changed')
            evidence[str(path)] = record['array_sha256']
        require(records[0]['initial_adapter_sha256'] == records[1]['initial_adapter_sha256'], 'Common adapter state differs')
        a, b = [load_file(str(path)) for path in paths]
        require(torch.equal(a['base.W'].view(torch.uint8), a['base.W.replay'].view(torch.uint8)), 'Control original/replay represented weight differs')
        base = {'represented_W_bytes_exact': torch.equal(a['base.W'].view(torch.uint8), b['base.W'].view(torch.uint8)),
            'gO': metrics(b['base.gO'], a['base.gO']), 'gI': metrics(b['base.gI'], a['base.gI']),
            'shape': list(a['base.gO'].shape), 'layouts': {mode: record['first_frozen_base_vjp']['layouts'] for mode, record in zip(('control', 'candidate'), records)}}
        if selected is None and base['represented_W_bytes_exact'] and base['gO']['raw_bytes_exact'] and not base['gI']['raw_bytes_exact']:
            selected = rank
        common = {name: metrics(b[name], a[name]) for name in ('v.X', 'v.A', 'v.B', 'v.Y', 'v.gO', 'output')}
        local, bucket = {}, {}
        for mode, arrays, record in zip(('control', 'candidate'), (a, b), records):
            prefix = 'text_model.layers.0.self_attn.v_proj.'
            expected = math.ceil(record['tokens'] / 1024)
            require(len(record['chunks']['A']) == len(record['chunks']['B']) == expected, 'Original chunk count differs')
            refs = {'A': torch.zeros_like(arrays['v.A'], dtype=torch.float64),
                'B': torch.zeros_like(arrays['v.B'], dtype=torch.float64)}
            chunk_deltas = []
            for index in range(expected):
                guard(start)
                ax, ah, ag = [arrays[f'v.A.chunk{index}.{name}'] for name in ('input', 'output', 'gO')]
                bh, by, bg = [arrays[f'v.B.chunk{index}.{name}'] for name in ('input', 'output', 'gO')]
                require(torch.equal(ah.view(torch.uint8), bh.view(torch.uint8)), 'A output is not actual B input')
                x = ax.double().reshape(-1, ax.shape[-1]); h = bh.double().reshape(-1, bh.shape[-1])
                ga = ag.double().reshape(-1, ag.shape[-1]); gb = bg.double().reshape(-1, bg.shape[-1])
                refs['A'].add_(ga.T.matmul(x)); refs['B'].add_(gb.T.matmul(h))
                if mode == 'candidate':
                    chunk_deltas.append({name: metrics(arrays[f'v.{name}.chunk{index}.gO'], a[f'v.{name}.chunk{index}.gO']) for name in ('A', 'B')})
            local[mode] = {name: metrics(arrays['pre_reduce.' + prefix + f'lora_{name}.weight'], ref) for name, ref in refs.items()}
            for name in ('A', 'B'):
                actual = arrays['pre_reduce.' + prefix + f'lora_{name}.weight'].double()
                global_pre[mode].setdefault(name, torch.zeros_like(actual)).add_(actual / 6)
                own_fp64[mode].setdefault(name, torch.zeros_like(refs[name])).add_(refs[name] / 6)
            bucket[mode] = [[p['name'] for p in group['ordered_parameters'] if p['requires_grad']] for group in record['fsdp_post_backward_groups']]
            if mode == 'candidate':
                local['chunk_incoming_control_candidate'] = chunk_deltas
        pre_names = sorted(n for n in a if n.startswith('pre_reduce.'))
        require(pre_names == sorted(n for n in b if n.startswith('pre_reduce.')) and len(pre_names) == 6, 'Pre-reduction gradient set differs')
        local_pair = {n: metrics(b[n], a[n]) for n in pre_names}
        ranks.append({'rank': rank, 'tokens': records[0]['tokens'], 'base': base, 'common': common,
            'LoRA_actual_operand_FP64_errors': local, 'pre_reduction_control_candidate': local_pair,
            'actual_trainable_bucket_members': bucket, 'actual_trainable_bucket_members_equal': bucket['control'] == bucket['candidate'],
            'reported_reduce_dtype': {mode: [{'module': g['module_fqn'], 'reduce_dtype': g['reduce_dtype'], 'orig_dtype': g['orig_dtype']} for g in record['fsdp_post_backward_groups']] for mode, record in zip(('control', 'candidate'), records)}})
        del a, b, refs; gc.collect()
    # Rank3 is the original largest vA outlier shard, global A rows18:24.
    reduction = {}
    for mode in ('control', 'candidate'):
        path = worker / mode / 'rank3.trace.safetensors'; arrays = load_file(str(path)); prefix = 'text_model.layers.0.self_attn.v_proj.'
        reduction[mode] = {}
        for name in ('A', 'B'):
            total = global_pre[mode][name]; rows = math.ceil(total.shape[0] / 6); lo = 3 * rows
            actual = arrays['final.' + prefix + f'lora_{name}.weight']
            reduction[mode][name] = {'global_row_interval': [lo, lo + actual.shape[0]],
                'against_FP64_mean_of_actual_local_BF16_gradients': metrics(actual, total[lo:lo + actual.shape[0]]),
                'against_FP64_mean_of_own_actual_operand_contractions': metrics(actual, own_fp64[mode][name][lo:lo + actual.shape[0]])}
        del arrays; gc.collect()
    shared_exact_first_vjp = selected is None
    if selected is None:
        selected = 3  # Original largest global vA shard; shared exact VJP accuracy control.
    frozen_reference = None
    if selected is not None:
        frozen_reference = {'rank': selected, 'selection': 'All first frozen VJPs byte-exact; rank3 common-operand accuracy control' if shared_exact_first_vjp else 'First rank with byte-identical represented W and incoming gO but differing actual gI', 'implementations': {}}
        common_reference = None
        for mode in ('control', 'candidate'):
            guard(start)
            arrays = load_file(str(worker / mode / f'rank{selected}.trace.safetensors'))
            g, w, actual = arrays['base.gO'], arrays['base.W'], arrays['base.gI']
            incoming = g.double().reshape(-1, g.shape[-1])
            if shared_exact_first_vjp and mode == 'candidate':
                reference = common_reference
            else:
                reference = torch.empty((incoming.shape[0], w.shape[1]), dtype=torch.float64)
                for col in range(0, w.shape[1], 512):
                    guard(start); reference[:, col:col + 512] = incoming.matmul(w[:, col:col + 512].double())
                reference = reference.reshape(actual.shape)
                if shared_exact_first_vjp:
                    common_reference = reference
            frozen_reference['implementations'][mode] = {'actual_gI_against_FP64_represented_operand_VJP': metrics(actual, reference),
                'against_FP64_VJP_rounded_once_to_BF16': metrics(actual, reference.to(torch.bfloat16)),
                'represented_W_shape': list(w.shape), 'gO_shape': list(g.shape), 'FP64_weight_tile_columns': 512}
            del arrays, reference, incoming; gc.collect()
    guard(start); require(not torch.cuda.is_initialized(), 'Reader initialized CUDA')
    same_local = all(m['raw_bytes_exact'] for row in ranks for m in row['pre_reduction_control_candidate'].values())
    report = {'schema': 'sft31_layer_owner_actual_operand_fp64_readout_v2', 'prepared_utc': datetime.now(timezone.utc).isoformat(),
        'status': 'DIAGNOSTIC_ACTUAL_OPERAND_REFERENCES_ONLY_ORIGINAL_GATE_UNCHANGED', 'job': str(job), 'rank_results': ranks,
        'first_frozen_same_operand_different_result_FP64': frozen_reference, 'rank3_global_vA_vB_reduction_reference': reduction,
        'all_local_pre_reduction_LoRA_gradients_byte_exact': same_local,
        'original_numerical_gate': False, 'tolerance_relaxation': False, 'training_quality': 'UNMEASURED',
        'whole_training_dram_gb_s': None, 'diagnostic_timing': True, 'trace_resources': completion,
        'evidence_sha256': evidence, 'reader_source_sha256': {str(Path(__file__).resolve()): sha(Path(__file__))},
        'reader_resources': {'cores': sorted(__import__('os').sched_getaffinity(0)), 'max_math_threads': 4,
            'peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024, 'elapsed_seconds': time.monotonic() - start, 'cuda_initialized': False},
        'limits': ['Actual operand contractions use FP64 CPU references, which are approximations to real arithmetic, not training quality.',
            'LoRA references preserve observed rounded BF16 intermediates/incoming gradients; they do not silently replace the original contract by an unrounded formula.',
            'Reduce-scatter comparison uses the FP64 mean of captured local gradients. It does not reconstruct or prove a particular NCCL kernel accumulation order.',
            'One actual first frozen VJP per rank was captured. FP64 covers the first same-operand/different-output rank, or rank3 as a common accuracy control when all first VJPs are exact; shared exact operands reuse the same FP64 contraction.',
            'Control W comes from original forward and checkpoint replay, not an extra read of the single-use saved-tensor slot; pointer metadata describes those observed tensors.',
            'CPU copies perturb execution scheduling; fresh case1 excludes precedingcase0 allocator/cache history. No repeatability/full60/SFT quality qualification.']}
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('job', type=Path); parser.add_argument('--output', type=Path, required=True); args = parser.parse_args()
    data = run(args.job.resolve())
    with args.output.open('x') as stream:
        json.dump(data, stream, indent=2, allow_nan=False); stream.write('\n')
    print(json.dumps({'status': data['status'], 'output': str(args.output.resolve()), 'sha256': sha(args.output), 'resources': data['reader_resources']}))
