"""CPU-only replay proof checks, split-key derivation and sampled FP64 readout."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from sft31_attention_tail_audit_v1 import tensor, values
from sft31_sdpa_fp64_reference_v1 import metrics


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 ** 2), b''): digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--job', type=Path, required=True)
    args = parser.parse_args(); worker = args.job / 'worker'
    replay = json.loads((worker / 'sdpa-replay.json').read_text())
    assert replay['status'] == 'completed' and replay['determinism_restored']
    plan = json.loads((Path(__file__).with_name('sft31-selected-sdpa-reference-plan-v1.json')).read_text())
    reference_root = Path(__file__).with_name('sft31-selected-sdpa-reference-v1')
    reference_report = json.loads((reference_root / 'readout.json').read_text())
    assert replay['FP64_source_reference']['sha256'] == sha(reference_root / 'readout.json')
    output = []
    for case in replay['cases']:
        source = next(c for c in plan['cases'] if c['rank'] == case['rank'])
        reference_case = next(c for c in reference_report['results'] if c['rank'] == case['rank'])
        assert sha(Path(reference_case['proof'])) == reference_case['proof_sha256']
        with np.load(reference_case['proof']) as proof:
            reference, rows, heads = proof['reference64'], proof['rows'].tolist(), proof['heads'].tolist()
        stages = []
        for stage in case['stages']:
            assert stage['status'] == 'completed'
            path, trace = Path(stage['proof']), Path(stage['trace'])
            assert sha(path) == stage['proof_sha256'] and sha(trace) == stage['trace_sha256']
            events = json.loads(trace.read_text())['traceEvents']
            backward = [e for e in events if e.get('cat') == 'kernel' and 'fmha_cutlassB' in e['name']]
            grids = sorted({tuple(e['args']['grid']) for e in backward})
            # Pinned getBlocksGrid returns (num_splits_key,num_heads,num_batches).
            assert all(g[1:] == (4, 1) for g in grids)
            expected = [1] if stage['mode'] == 'deterministic' else ([16] if case['tokens'] == 1024 else [16, 32])
            assert sorted({g[0] for g in grids}) == expected
            raw = tensor(path, 'gQ')[0][:, rows][heads]
            sampled, failures, row_failures = metrics(reference, values(raw), rows, heads, plan['policy'])
            stages.append({'index': stage['index'], 'mode': stage['mode'], 'same_actual_FMHA_kernel_names': stage['actual_kernel_names'],
                'observed_backward_grid': [list(g) for g in grids], 'backward_kernel_count': len(backward),
                'num_splits_key_from_actual_grid_and_pinned_source': expected,
                'versus_capture': stage['versus_captured_control'],
                'versus_previous_default': stage['versus_previous_default'],
                'sampled_FP64': sampled, 'sampled_zero_reference_row_failures': int(np.sum(row_failures & (np.linalg.norm(reference, axis=-1) == 0))),
                'strict_budget_failure_not_waived': bool(failures.any() or row_failures.any())})
        pairs = []
        for first, second in ((0, 1), (1, 3)):
            a, b = [tensor(Path(case['stages'][i]['proof']), 'gQ')[0] for i in (first, second)]
            delta = a != b
            expected = case['stages'][second]['versus_previous_default']['gQ']['raw_unequal_elements']
            assert int(delta.sum()) == expected
            pairs.append({'stages': [first, second], 'unequal_query_gradient_elements': expected,
                'first1024_token_unequal_elements': int(delta[:, :1024].sum()),
                'tail_unequal_elements': int(delta[:, 1024:].sum())})
        output.append({'rank': case['rank'], 'tokens': case['tokens'], 'default_repeatability_pairs': pairs,
            'stages': stages, 'deterministic_repeatability': 'UNMEASURED_ONE_PASS'})
    sources = Path(__file__).with_name('sft31-attention-tail-primary-sources-v1')
    result = {'schema': 'sft31_actual_sdpa_repeatability_independent_readout_v1',
        'worker_report_sha256': sha(worker / 'sdpa-replay.json'), 'receipt_sha256': sha(args.job / 'receipt.json'),
        'reader_sha256': sha(Path(__file__)), 'cases': output,
        'split_key_source': {'attention_backward.cu_sha256': sha(sources / 'attention_backward.cu'),
            'kernel_backward.h_sha256': sha(sources / 'kernel_backward.h'), 'Torch_git': 'cf30153c4c131c8164ee7798e5022d810682e2cb',
            'local_lines': 'kernel_backward.h 850-851 getBlocksGrid = (num_splits_key,num_heads,num_batches); attention_backward.cu 830-843 deterministic mode forces one key split'},
        'interpretation': 'Default same-source/common-input T2047 query-gradient variation is directly observed before RoPE and independent of managed projection code. This matches the pinned split-key kernel nondeterministic accumulation contract. T1024 three default passes are exact. This does not identify a unique full-model causal contribution or establish training quality.',
        'forward_Y_and_default_K_V_exact': all(s['versus_capture'][k]['raw_unequal_elements'] == 0
            for c in output for s in c['stages'] if s['mode'] == 'default' for k in ('Y', 'gK', 'gV')),
        'accuracy_reference_scope': 'Retained same represented BF16 Q/K/V/gO sampled FP64 causal SDPA VJP, all32 heads/fixed selected rows. Native/common zero-row and element-budget failures stay failures.',
        'original_full_gradient_gate_changed': False, 'training_quality': 'UNMEASURED',
        'no_further_GPU_job_requested': True}
    assert result['forward_Y_and_default_K_V_exact']
    path = args.job / 'sdpa-repeatability-readout-v1.json'
    with path.open('x') as stream: json.dump(result, stream, indent=2, allow_nan=False); stream.write('\n')
    print(json.dumps({'output': str(path), 'default_pairs': [c['default_repeatability_pairs'] for c in output]}))


if __name__ == '__main__': main()
