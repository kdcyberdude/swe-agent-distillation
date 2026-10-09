"""Bounded metadata-only current two-layer failure and next-reference decision."""
import ast
import hashlib
import json
import os
from pathlib import Path
import resource
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
Q = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs'
OUT = HERE / 'sft31-current-two-layer-numerical-decision-resume-20261009-v1.json'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    started = time.monotonic()
    assert os.sched_getaffinity(0) == {46} and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    assert resource.getrlimit(resource.RLIMIT_AS)[0] <= 256 * 2**20
    actual = Q / 'sft31_ignored_frozen_two_layer_CPU_readout_resume_20261009_v2'
    readout = actual / 'worker/result.json'
    d = json.loads(readout.read_text())
    receipt = json.loads((actual / 'receipt.json').read_text())
    assert receipt['exit_code'] == 0 and receipt['reason'] == 'completed' and not receipt['timed_out']
    assert d['status'] == 'CURRENT_TWO_LAYER_CUDA_LOADER_OWNER_SUBSET_ASSESSED'
    assert d['device_state_and_owner_lifetime_qualified'] and d['original_numerical_gate'] is False
    failures = [{ 'rank': row['rank'], 'case': row['case'], 'parameter': name,
                 **{key: value[key] for key in ('relative_l2', 'cosine', 'reference_rms',
                    'max_abs', 'max_error_over_reference_rms', 'unequal_elements')}}
                for row in d['numerical_rows'] for name, value in row['metrics'].items()
                if not value['numerically_qualified']]
    assert len(failures) == 6
    assert all(row['metrics']['output']['raw_bytes_exact'] for row in d['numerical_rows'])
    input_rows = [{ 'rank': row['rank'], **row['metrics']['input_vjp']}
                  for row in d['numerical_rows'] if row['case'] == 0]
    assert all(row['numerically_qualified'] for row in input_rows)
    assert [row['rank'] for row in input_rows if row['raw_bytes_exact']] == [0, 1]
    old = HERE / 'sft31-layer-owner-backward-localization-decision-v1.json'
    plan = HERE / 'sft31-attention-tail-source-localization-plan-v1.json'
    old_d, old_p = [json.loads(p.read_text()) for p in (old, plan)]
    worker = HERE / 'sft31_ignored_frozen_two_layer_worker_resume_20261009_v2.py'
    # Only immutable source and metadata; no captured tensor payload or old FP64 reference is evaluated.
    tree = ast.parse(worker.read_text())
    assert any(isinstance(n, ast.FunctionDef) and n.name == 'instrument' for n in tree.body)
    record = {'status': 'CURRENT_GATE_FALSE_LOCAL_PRE_REDUCTION_OPERANDS_REQUIRED',
        'actual_current_readout': str(readout), 'original_numerical_gate': False,
        'original_tolerances_unchanged': d['tolerances_predeclared_unchanged'], 'failed_rows': failures,
        'earned_current': {'all13_local_frozen_BF16_state_equal': True, 'all_final_outputs_exact': True,
            'case0_input_VJPs': input_rows, 'all_case0_input_VJPs_qualified': True,
            'common_initial_adapter_state_exact': True,
            'FSDP_managed_frozen_control_candidate': [13, 0], 'owner_lifetimes_qualified': True},
        'location_known_current': 'Differences exist in already reduced LoRA gradients; current retained output lacks local pre-reduction and attention/RoPE boundaries. Six reduced-shard failures do not establish six independent local failures.',
        'old_capture_reuse': {'source_compatible_hypothesis': old_d['status'],
            'prior_first_local_boundary': 'layer5 full-attention q_norm incoming gY; after attention/RoPE and before norm VJP; multi-chunk tails only in original captured pair',
            'current_operand_identity_verified': False, 'prior_numerical_reference_reused': False,
            'reason': 'Equal source/fixture seeds/global final output do not establish equal internal represented inputs, incoming gradients or reduction order. The current worker used current native source and row-first loading, and both cases; prior capture was fresh case1 only. No current q_norm/attention/RoPE operands were retained.'},
        'next_cheapest_decision': {'phase1': 'Source-exact two-layer current pair, fresh case1 only; capture local pre-reduction LoRA gradients and ordered current layer5 q_norm/RoPE/efficient-attention boundaries. Preserve default native math, source/weight/seed/shape/stride/incoming witnesses. Compare per-rank local boundaries before reduced outputs.',
            'capture_scope': 'Retain all-rank small metadata and local pre-reduction LoRA gradients. For common-input high-precision only, retain rank4 T2051, Q heads20:24, tile1024:2048, matching KV head2 and keys0:2048, actual represented BF16 post-RoPE Q/K/V, BF16 cos/sin and incoming gradient; no additional frozen-weight gather.',
            'phase2_if_first_gQ_differs': 'Reuse exact earned retained operands, then three default efficient-SDPA backward repeats and three strict deterministic single-split repeats with flag restoration. Compare FP32 pre-cast and BF16 final gQ against FP64 causal softmax-attention on the SAME represented inputs/incoming gradient. This distinguishes repeatability from accuracy.',
            'phase2_if_gQ_exact_and_pre_RoPE_differs': 'Assess represented BF16 rotary multiply/add/split accumulation against FP64 branch products with explicit original BF16 rounding boundaries. Do not test a later primitive using already different incoming gradients as though inputs were common.',
            'predeclared_new_component_bounds': old_p['highest_value_next_check']['predeclared_new_component_bounds'],
            'capture_cost_limit': {'GPU': [0,1,2,3,4,5], 'CPU': 18, 'RSS_GiB': 48, 'NVML_increment_MiB_per_GPU': 8192, 'controller_seconds': 280, 'queue_seconds': 300, 'retained_bytes': 2**30, 'GPU_AS_policy': 'inherited original; do not impose a hard VA cap'},
            'standalone_reference_cost_limit': old_p['highest_value_next_check']['budget'],
            'cost_reason': 'Current exact component pair cost48.676s; a fresh case1 capture needs the same six-rank topology but no full60 model load. Cheaper metadata proves loader equality but cannot supply unobserved local operands. A standalone reference needs only one saved head-group/tile and no model.',
            'queue_ready': False, 'dispatch_admitted': False},
        'fullmodel_owner_promotion': False, 'training_quality': 'UNMEASURED', 'performance_claim': False,
        'source_sha256': {str(p): sha(p) for p in [Path(__file__).resolve(), worker, readout,
            actual/'job.json', actual/'receipt.json', old, plan, HERE/'sft31-layer-owner-lora-fp64-readout-v2.json']},
        'CPU': {'affinity': sorted(os.sched_getaffinity(0)), 'AS_bytes': resource.getrlimit(resource.RLIMIT_AS)[0],
            'RSS_HWM_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024, 'seconds': time.monotonic()-started,
            'framework_imports': 0, 'GPU_calls': 0, 'tensor_payload_reads': 0}}
    with OUT.open('x') as stream:
        json.dump(record, stream, indent=2, allow_nan=False); stream.write('\n')
    print(json.dumps({'decision': str(OUT), 'sha256': sha(OUT), 'failed_rows': len(failures)}))


if __name__ == '__main__':
    main()
