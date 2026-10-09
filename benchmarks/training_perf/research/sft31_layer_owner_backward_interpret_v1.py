"""Small append-only interpretation of the verified trace; no CUDA or rerun."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import time


if __name__ == '__main__':
    import torch
    from safetensors import safe_open
    parser = argparse.ArgumentParser(); parser.add_argument('report', type=Path)
    parser.add_argument('--output', type=Path, required=True); args = parser.parse_args()
    started = time.monotonic(); torch.set_num_threads(4); torch.set_num_interop_threads(1)
    report = json.loads(args.report.read_text()); job = Path(report['job']); rows = []
    for rank in (0, 1, 3, 4):
        point = report['rank_results'][rank]['first_observed_different_gradient']; key = point['array']
        assert key == 'module.layer5.attention.q_norm.call0.gY'
        paths = [job / 'worker' / mode / f'rank{rank}.backward.safetensors' for mode in ('control', 'candidate')]
        values = []
        for path in paths:
            with safe_open(path, framework='pt', device='cpu') as reader:
                values.append(reader.get_tensor(key))
        indices = values[0].ne(values[1]).nonzero()
        tokens, counts = indices[:, 1].unique(return_counts=True)
        assert indices.shape[0] == point['metrics']['unequal_elements'] and tokens.min().item() >= 1024
        rows.append({'rank': rank, 'tokens': report['rank_results'][rank]['tokens'],
            'first_boundary': key, 'unequal_elements': indices.shape[0],
            'first_changed_token': tokens.min().item(), 'last_changed_token': tokens.max().item(),
            'changed_tokens_and_counts': dict(zip(map(str, tokens.tolist()), counts.tolist())),
            'all_first1024_tokens_raw_values_equal': True,
            'first_boundary_metrics': point['metrics']})
        del values, indices
    assert all(report['rank_results'][rank]['different_gradient_count'] == 0 for rank in (2, 5))
    assert report['first_shared_incoming_different_primitive_FP64'] is None
    assert not torch.cuda.is_initialized()
    result = {'schema': 'sft31_actual_backward_localization_decision_v1',
        'status': 'EARLIEST_CAPTURED_DIFFERENCE_BEFORE_LAYER5_QUERY_NORM_BACKWARD',
        'job': str(job), 'first_boundary_spatial_scope': rows,
        'findings': ['All13 actual represented control/candidate W digests, observed forward inputs/outputs and raw norm operands are equal.',
            'All earlier captured layer5 MLP down/up/gate VJPs, norm VJPs and residual/gating branch gradients are byte-exact.',
            'The first different boundary is the incoming gradient of layer5 full-attention q_norm, after attention and RoPE backward and before its original norm VJP.',
            'Only multi-chunk ranks0/1/3/4 differ. Every first1024token entry at this boundary is equal; differences are confined to later chunks. Single-chunk ranks2/5 have no captured gradient differences.',
            'No observed original native/norm primitive receives equal incoming gradient and emits a different input gradient. Later primitive differences follow already-different incoming gradients.',
            'The difference begins before the LoRA reduction. Changed reduce-scatter arithmetic alone cannot explain this first local boundary.'],
        'supported_scope': 'Localize to the unobserved attention/RoPE reverse region feeding the query norm, including possible split/cat/branch accumulation. The retained trace does not distinguish these operations.',
        'not_proved': ['Which attention/RoPE operator first differs, or whether arithmetic/branch accumulation/layout/scheduling is responsible.',
            'Post-RoPE Q/K/V actual forward values and actual incoming query gradient before RoPE were not captured.',
            'Live primitive gO/gI stride and pointer alignment were not recorded; CPU gradient clones preserve values, not live layouts.',
            'actual_order_equal in the V1 report compares complete event metadata including replay pointer addresses; false does not establish different gradient-event scheduling.',
            'One instrumented pair cannot establish same-implementation repeatability, incorrectness, higher precision superiority or training-quality change.'],
        'higher_precision_affected_operation': {'status': 'PENDING_IDENTIFICATION_AND_ACTUAL_OPERANDS',
            'reason': 'There is no shared-incoming differing captured primitive to evaluate. Applying FP64 to a later norm/native VJP with already-different incoming gradients would not test the first affected operation.',
            'predeclared_test': 'After retaining actual post-RoPE query incoming gradient and common Q/cos/sin branch operands, compare observed RoPE VJP to FP64 represented-operand branch products and exact split/cat accumulation; if mismatch begins earlier, isolate attention dQ using its actual Q/K/V/P/upstream operands. Record rL2,cosine,maxAbs/referenceRMS and once-rounded BF16, without tolerance changes.',
            'execution': 'Proposal only. No GPU retry or full-model launch authorized by this reader.'},
        'decision': 'Preserve the original90tensorpair numerical gatefalse. The actual two-layer forward/owner/lifetime evidence remains separately useful. Do not claim the frozen W VJP is faulty or qualify full60/training quality from this diagnostic.',
        'original_numerical_gate': False, 'tolerance_relaxation': False,
        'training_quality': 'UNMEASURED', 'diagnostic_timing': True, 'whole_training_dram_gb_s': None,
        'evidence_sha256': {str(args.report.resolve()): hashlib.sha256(args.report.read_bytes()).hexdigest()},
        'reader_source_sha256': {str(Path(__file__).resolve()): hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
        'reader_resources': {'cores': sorted(os.sched_getaffinity(0)), 'math_threads': 4,
            'peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            'elapsed_seconds': time.monotonic() - started, 'cuda_initialized': False}}
    assert result['reader_resources']['peak_rss_bytes'] <= 4 * 1024**3 and time.monotonic() - started < 110
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2); stream.write('\n')
    print(json.dumps({'output': str(args.output), 'sha256': hashlib.sha256(args.output.read_bytes()).hexdigest(),
        'spatial': [{k:v for k,v in row.items() if k != 'changed_tokens_and_counts' and k != 'first_boundary_metrics'} for row in rows],
        'resources': result['reader_resources']}))
