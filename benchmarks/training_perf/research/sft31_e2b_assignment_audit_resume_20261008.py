"""Bounded CPU audit of E2B assignment, raw gradients and retained GPU waits."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RESULTS = ROOT / 'benchmarks/results/training_perf'


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def run():
    control = RESULTS / 'e2b_six_original_v3_r12'
    balanced = RESULTS / 'e2b_six_balanced_v3_r12'
    a, b = read(control / 'result.json'), read(balanced / 'result.json')
    for key in ('inputs_sha256', 'source_sha256', 'model_config_sha256', 'checkpoint_header_sha256',
                'checkpoint_bytes', 'uuids', 'lora_rank', 'lora_alpha', 'attention', 'activation_storage'):
        assert a[key] == b[key], key
    assert all(x['initial_adapter_sha256'] == y['initial_adapter_sha256'] for x, y in zip(a['per_rank'], b['per_rank']))
    examples = []
    architecture = lambda rank: 'SM120' if rank in (0, 1, 5) else 'SM89'
    for index in range(6):
        old_rank, new_rank = [result['example_order'].index(index) for result in (a, b)]
        x, y = a['per_rank'][old_rank]['rows'][1], b['per_rank'][new_rank]['rows'][1]
        assert x['input_tokens'] == y['input_tokens'] and x['target_tokens'] == y['target_tokens']
        examples.append({'example_index': index, 'old_rank': old_rank, 'new_rank': new_rank,
            'architecture': [architecture(old_rank), architecture(new_rank)],
            'architecture_same': architecture(old_rank) == architecture(new_rank),
            'input_tokens': x['input_tokens'], 'target_tokens': x['target_tokens'],
            'loss_contributions': [x['global_loss_contribution'], y['global_loss_contribution']],
            'forward_loss_exact': x['global_loss_contribution'] == y['global_loss_contribution'],
            'loss_delta': y['global_loss_contribution'] - x['global_loss_contribution']})
    helper = HERE / 'sft31_gpu_input_layout_sft_pair_readout_v1.py'
    spec = importlib.util.spec_from_file_location('_balance_raw_array_audit', helper)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    import numpy as np
    names = {f'parameter_{i}': name for i, name in enumerate(a['per_rank'][0]['parameter_names'])}
    raw = module.arrays(control / 'rank0.gradients.safetensors', balanced / 'rank0.gradients.safetensors', names, np, gradient=True)
    assert raw['raw_ordered_tensor_sha256'] == [result['per_rank'][0]['rows'][1]['gradient_sha256'] for result in (a, b)]
    layers = []
    for index in range(35):
        tensors = [tensor for tensor in raw['named_tensors'] if f'.layers.{index}.' in tensor['name']]
        norm = sum(t['reference_square_sum'] for t in tensors)
        error = sum(t['error_square_sum'] for t in tensors)
        layers.append({'layer': index, 'reference_square_sum': norm, 'error_square_sum': error, 'relative_l2': (error / norm) ** .5})
    old = RESULTS / 'e2b_six_recompute_8k_trajectory_deep_5090_v2_r12'
    wait = read(old / 'collective-wait-analysis.json')
    profile = read(old / 'profile-summary.json')[0]
    current_path = RESULTS / 'gpu_queue/jobs/e2b_sft_quality_pointer_v1_r6/worker/result.json'
    current = read(current_path)
    current_rows = [{'rank': rank['rank'], **{key: row[key] for key in ('repetition', 'batch_index', 'input_tokens',
        'target_tokens', 'forward_seconds', 'backward_seconds')}} for rank in current['per_rank'] for row in rank['rows'][1:]]
    report = {'schema': 'sft31_resume_20261008_e2b_assignment_audit_v1',
        'status': 'prior_balance_difference_precedes_DDP_current_balance_unqualified',
        'prior_control': {'common_source_sha256': a['source_sha256'],
            'common_initial_adapter_sha256': a['per_rank'][0]['initial_adapter_sha256'],
            'common_inputs_sha256': a['inputs_sha256'], 'example_orders': [a['example_order'], b['example_order']],
            'per_example_forward_loss': examples, 'actual_preclip_gradient_relative_l2': raw['combined_relative_l2'],
            'all_initial_LoRA_A_gradients_exact_zero': all(t['byte_exact'] and t['nonzero_elements'] == [0, 0]
                for t in raw['named_tensors'] if '.lora_A.' in t['name']),
            'per_layer_gradient_diagnostics': layers,
            'largest_named_gradients': sorted(raw['named_tensors'], key=lambda t: t['relative_l2'] or 0, reverse=True)[:10],
            'finding': 'Both same-architecture moves preserve exact forward loss; all four cross-architecture moves change forward loss before NCCL. Source, represented fixture and initial adapters match. DDP permutation changes reduction rounding too, but cannot solely explain forward differences. These records do not identify the first primitive or establish either architecture inaccurate.',
            'accuracy_status': 'Retain the 27.4% gradient deviation and unqualified 28.5% speed gain.'},
        'old_profile': {'scope': wait['scope'], 'rank0_collective_seconds': wait['kernel_seconds'],
            'logical_BF16_payload_bytes': wait['allreduce_bf16_payload_bytes'],
            'kernel_union_seconds': profile['kernel_union_seconds'],
            'diagnostic_host_span_seconds': profile['diagnostic_host_phase_span_seconds'],
            'activity_means_during_rank0_collective': [{'physical_gpu': rank['physical_gpu'],
                **{key: value['mean_during_kernel'] for key, value in rank['metrics'].items()}} for rank in wait['per_gpu']],
            'interpretation': 'Rank0 zero tensor activity with peers computing supports arrival imbalance. Kernel duration divided by payload is not a wire rate. This profile predates the qualified pointer AV configuration.'},
        'current_pointer': {'result': str(current_path), 'config': {key: current[key] for key in
            ('softmax', 'checkpoint_cache', 'assignment', 'inputs_sha256')}, 'rows': current_rows,
            'workload_limits': 'Each batch has six whole sequences, one per rank: 7,180–8,166 inputs and 35–544 supervised targets. Permutation has modest freedom; splitting/truncation would change causal context. Backward phase includes collectives and cannot measure independent rank compute.'},
        'objective': 'Local loss = (-sum supervised token logprobs) * 6 / global_target_tokens. DDP averaging yields the global sum divided by global_target_tokens in real arithmetic. Permute whole examples only; retain masks, multiplicity, batches, initial state and optimizer steps. Per-rank or per-repository renormalization would change the objective.',
        'implementation_guard': 'sft.py currently rejects varying assignment != original. Batch tensors for updates2+ explicitly use original rank::world. Reordering only batch0 or deleting the guard alone does not implement variable-batch assignment.',
        'simple_candidate': {'name': 'whole-sequence swaps within architecture', 'groups': [[0, 1, 5], [2, 3, 4]],
            'preserved_paths': 'Examples retain the SM120 dense attention/32GiB MLP cache branch or the SM89 packed pointer AV/24GiB MLP cache branch. Ring reduction order can still round differently.',
            'rule': 'Use measured unblocked card costs including token length, full-attention T squared, supervised-head chunks and cache policy. Avoid fitting backward times that contain arrival waits.',
            'limit': 'Three similar cards within each architecture and nearly equal lengths provide modest gains; these swaps cannot recover the earlier cross-architecture waiting gap.',
            'screen': 'One matched update from a common reset; bind local pre-reduction named gradients to the same examples and compare final DDP gradients with the unchanged numerical gate. Later quality only for a useful numerically qualified change.',
            'metadata': 'Retain original canonical batch hashes plus per-batch rank permutations and exact example/mask multiset proof. Preserve stable task IDs and global totals.', 'ready': False},
        'cross_architecture': {'objective_preserved': True, 'hardware_arithmetic_path_preserved': False,
            'prerequisite': 'Same represented local operation inputs and incoming gradients against FP64, followed by a bounded current-pipeline screen if current hardware evidence predicts a gain.', 'promotion_allowed': False},
        'next_operation': {'status': 'proposal_not_GPU_admitted',
            'scope': 'Replay retained actual native GPU2 update2 BF16 local attention operands on GPU0 and GPU2 serially. Capture original QK score, scaled/masked score, FP32 softmax, BF16 P, AV and primitive VJPs; localize the first divergence on identical inputs. FP64 references retain each native BF16 cast boundary independently.',
            'reuse': 'Actual GPU2 T8166 AV-reference-proof.safetensors already stores selected represented BF16 P rows, all BF16 V and FP64 dot/absolute-product references. A GPU0 AV bridge can reuse this. Selected M changes dispatch; full original M/T geometry with retained P rows in position is preferable. Zero unassessed rows are an accuracy probe and cannot qualify full-input performance.',
            'bounds': {'relative_l2': .005, 'cosine': .99998, 'max_abs_over_reference_RMS': .05,
                'assessment': 'Inspect BF16 rounding floor, row percentiles, conditioning and significant outliers separately. Preserve old gates; a native failure does not pass the candidate.'},
            'resources': {'GPU': 'root assigns GPU0 and GPU2 serially; GPU6 excluded', 'timeout_seconds_per_GPU': 90,
                'max_gpu_memory_gib': 8, 'cpu_threads': 2, 'max_host_ram_gib': 4, 'full_model_load': False},
            'ready': False, 'remaining_preparation': 'Dispatch-faithful backend entry and exact retained operand/reference source pins; no reservation or launch selected.'},
        'evidence_sha256': {str(path): sha(path) for path in (control / 'result.json', balanced / 'result.json',
            balanced / 'comparison.json', control / 'launch.json', balanced / 'launch.json', balanced / 'code/sft.py',
            control / 'rank0.gradients.safetensors', balanced / 'rank0.gradients.safetensors', old / 'collective-wait-analysis.json',
            old / 'profile-summary.json', current_path, ROOT / 'benchmarks/results/training_perf/inputs/sft_e2b_8k_varying_v1.json',
            ROOT / 'benchmarks/training_perf/sft.py', ROOT / 'benchmarks/training_perf/window_attention.py',
            ROOT / 'benchmarks/training_perf/selective_checkpointing.py', helper, Path(__file__))}}
    return report


if __name__ == '__main__':
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[-2:])
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[key] = '2'
    began = time.monotonic()
    report = run()
    report['CPU_resources'] = {'affinity': sorted(os.sched_getaffinity(0)), 'elapsed_seconds': time.monotonic() - began,
        'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024, 'Torch_imports': int('torch' in sys.modules), 'GPU_contexts': 0}
    path = HERE / 'sft31-resume-20261008-e2b-assignment-audit.json'
    with path.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'output': str(path), 'sha256': sha(path), 'CPU_resources': report['CPU_resources']}))
