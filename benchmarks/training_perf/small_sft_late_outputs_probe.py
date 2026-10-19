"""One storage-only model screen against the retained native one-update control."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess


def read(path):
    return json.loads(path.read_text())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--control', type=Path, required=True)
    parser.add_argument('--compressible-extension', type=Path, required=True)
    args = parser.parse_args()
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[2]
    folder = output/'candidate'
    command = [str(root/'benchmarks/.venv/bin/torchrun'), '--standalone', '--nproc-per-node=6', '--',
        str(Path(__file__).with_name('small_sft_late_outputs_run.py')), '--output', str(folder),
        '--candidate', 'optimized', '--attention-cache', '--resident-cache', '--repeats', '1',
        '--compressible-extension', str(args.compressible_extension)]
    with (output/'candidate.stdout').open('x') as stdout, (output/'candidate.stderr').open('x') as stderr:
        process = subprocess.run(command, stdout=stdout, stderr=stderr, cwd=root, timeout=180,
            env=dict(os.environ, PYTHONPATH=str(Path(__file__).parent)+os.pathsep+str(root)))
    assert process.returncode == 0, process.returncode
    result = read(folder/'result.json')
    control = read(args.control/'native/result.json')
    assert result['world_size'] == 6 and result['lora_rank'] == 32 and result['campaign_mutations'] == 0
    assert result['useful_model_training_flops_estimate'] == 2590246697959424
    assert result['measured_loop']['updates'] == 1 and not result['diagnostic_timing']
    for key in ('inputs_sha256', 'checkpoint_header_sha256', 'model_config_sha256', 'example_order',
                'lora_rank', 'lora_alpha', 'precision'):
        assert result[key] == control[key], key
    tokens = (32140, 32101, 32212, 32142, 32078, 32157)
    states, reports = [], []
    native_support = read(args.control/'result.json')['supports']
    for rank in range(6):
        states.append(read(folder/f'rank{rank}.training-state.json'))
        assert len(states[-1]['tensors']) == 400 and states[-1]['tensors'] == states[0]['tensors']
        assert not (folder/f'rank{rank}.training-state.safetensors').exists()
        native_state = read(args.control/f'native/rank{rank}.training-state.json')
        exact = sum(value == native_state['tensors'][key] for key, value in states[-1]['tensors'].items())
        rows = read(folder/f'rank{rank}.json')['rows']
        native_rows = read(args.control/f'native/rank{rank}.json')['rows']
        assert len(rows) == 2 and rows[0]['warmup'] and not rows[1]['warmup']
        assert all(row['input_tokens'] == tokens[rank] and math.isfinite(row['adapter_grad_norm']) for row in rows)
        run = read(folder/f'rank{rank}.runner-complete.json')
        assert run['attention_calls'] == {'local': 112, 'global': 28}
        cache, mlp = run['attention_cache'], run['mlp_replay']
        assert cache['cached_output_bytes'] == mlp['bytes'] == 0
        assert cache['cached_forward_calls'] == cache['reused_forward_calls'] == 14
        assert mlp['saved'] == mlp['reused'] == 70 and mlp['peer']['bytes'] == 0
        assert mlp['peer']['rows'] == 12288 and mlp['peer']['forwards'] == mlp['peer']['backwards'] == 70
        sparse = mlp['late_sparse_outputs']
        assert sparse['bytes'] == sparse['logical_bytes'] == 0 and sparse['saved'] == sparse['reused'] == 40
        assert sorted(sparse['layers']) == list(range(15, 35))
        assert sparse['peak_logical_bytes'] == 20*tokens[rank]*1536*2
        assert sparse['peak_bytes'] == 20*native_support[rank]['target_count']*1536*2
        allocator = read(folder/f'rank{rank}.allocator.json')['stats']
        assert allocator['num_ooms'] == allocator['num_alloc_retries'] == 0
        memory = read(folder/f'rank{rank}.compressed-attention.json')
        assert memory['passed'] and memory['combined_reserved_peak_upper_bytes'] <= (23 if rank in (2, 3, 4) else 30)*2**30
        native_memory = read(args.control/f'native/rank{rank}.compressed-attention.json')
        reports.append(dict(rank=rank, exact_state_tensors=exact, sparse=sparse,
            gradient_norms=[row['adapter_grad_norm'] for row in rows],
            native_gradient_norms=[row['adapter_grad_norm'] for row in native_rows],
            combined_reserved_peak_upper_bytes=memory['combined_reserved_peak_upper_bytes'],
            native_combined_reserved_peak_upper_bytes=native_memory['combined_reserved_peak_upper_bytes']))
    assert sum(p.stat().st_size for p in output.rglob('*') if p.is_file()) < 2**30
    (output/'result.json').write_text(json.dumps(dict(passed=True, reports=reports,
        all_native_state_tensors_exact=all(row['exact_state_tensors'] == 400 for row in reports),
        scope='Storage-only one-update model/memory screen; all dense forward/backward products retained. '
              'Native control reused from warm-support proof. State equality and representation/memory checks are separate. '
              'No speed, sustained MFU, heldout quality, or equivalent-quality job claim; no model binaries.'), indent=2)+'\n')
