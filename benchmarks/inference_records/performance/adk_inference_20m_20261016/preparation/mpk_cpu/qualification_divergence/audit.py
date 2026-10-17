"""CPU-only closure inventory; reuse existing numerical and grading audits."""
import datetime
import hashlib
import json
from pathlib import Path

ROOT = Path('/home/kd/Desktop/proj/gemma_swe')
PREP = ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation'
OUT = Path(__file__).parent

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def load(path):
    return json.loads(Path(path).read_text())

rows = []
sources = {}
for i in range(32):
    paired = PREP/f'qwen_functional_shard{i:02d}_v2_closed_audit_v{2 if i == 0 else 1}.json'
    independent = PREP/f'qwen_functional_shard{i:02d}_independent_inputs_audit_v{1 if i < 3 else 2}.json'
    if not paired.exists() or not independent.exists():
        break
    a, b = load(paired), load(independent)
    assert a['shard'] == b['shard'] == i
    assert a['shard_complete'] and a['shard_paired_no_regression'] and b['completed']
    assert a['exact_token_pairs'] == a['paired_examples']
    assert not a['native_correct_candidate_incorrect']
    assert b['actual_active_bindings'] == len(b['actual_inputs'])
    assert all(r['native_BF16_bits_equal'] and r['original_checkpoint_weight_and_scale_hash_match'] for r in b['actual_inputs'])
    receipts = {p: h for p, h in a['source_sha256'].items() if p.endswith('/receipt.json')}
    assert len(receipts) == 1
    for p, h in receipts.items():
        assert digest(p) == h
        assert load(p)['exit_code'] == 0
    sources.update({str(paired): digest(paired), str(independent): digest(independent), **receipts})
    rows.append(dict(shard=i, exact_pairs=a['exact_token_pairs'], active_bindings=b['actual_active_bindings'],
                     dataset_cases_per_seed=a['shard_counts'], zero_dispatch_batches=a.get('zero_dispatch_candidate_batches', 'legacy audit has no per-batch zero-dispatch field')))

names = ['31b_b1_functional_closed_audit_v1.json', '31b_qualified_native10m_closed_audit_v1.json',
         '31b_qualified_native10m_phase_audit_v1.json', '31b_concurrency2_screen_closed_audit_v1.json',
         'e2b_native_state_control_CPU_v2.json', 'e2b_native_state_v1_superseded_before_launch.json',
         'e2b_API_state_controller_CPU_v2.json']
for name in names:
    sources[str(PREP/name)] = digest(PREP/name)
native = load(PREP/names[1]); quality = load(PREP/names[0]); screen = load(PREP/names[3])
assert native['seconds'] == 600 and native['valid_real_600second_actor_window']
assert quality['unique_full_examples'] == 1501 and quality['full_quality_qualified']
assert not screen['paired_frozen_screen_passed'] and screen['conservative_concurrency_gain'] is None
specpath = ROOT/'benchmarks/training_perf/research/inference_e2b_native_state_control_20261017_v2.json'
spec = load(specpath); sources[str(specpath)] = digest(specpath)
for name, expected in spec['files_sha256'].items():
    path = Path(spec['bundle'])/name
    assert digest(path) == expected
    sources[str(path)] = expected
for key, hashkey in [('input', 'input_sha256'), ('control_spec', 'control_spec_sha256'), ('closed_control_audit', 'closed_control_audit_sha256')]:
    assert digest(spec[key]) == spec[hashkey]
    sources[spec[key]] = spec[hashkey]

result = dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), CPU_only=True,
    verification_scope='Audit/receipt/source-pin checks only. Existing numerical and full grading results reused, not rerun.',
    qwen=dict(contiguous_closed_shards=len(rows), total_shards=32,
              exact_pairs=sum(r['exact_pairs'] for r in rows), active_bindings=sum(r['active_bindings'] for r in rows),
              full_quality_qualified=False, rows=rows),
    native31b=dict(full_examples=1501, scores=quality['scores'], window_seconds=600,
                   prefill_tokens_per_second=native['request_metrics']['computed_prefill_tokens_per_prefill_second'],
                   decode_tokens_per_second=native['request_metrics']['generation_tokens_excluding_first_per_decode_second'],
                   MFU_reference_percent=native['useful_matrix_MFU_reference_bounds_percent'],
                   energy_joules=native['observed_board_energy_joules']),
    concurrency31b=dict(rejected=True, measured_responses=screen['measured_responses'],
                       token_sequence_changes=sum(not r['tokens_identical'] for r in screen['frozen_gate_differences'])),
    E2B=dict(native_state_v2_source_closure=True, model_responses_planned=9,
             native_state_v1='superseded before launch: zero model startups, V1 observer incompatible with installed API V2 runner',
             CPU_state_cases=10, CPU_controller_cases=8, API_controller_cases=14,
             next_gate='Exact original nine native responses then loaded-state snapshot; only after independent closure admit the exact failed six-request API observation.',
             causal_root_cause_proven=False),
    persistent_decoding=dict(E2B=False, Gemma31B=False, Qwen=False,
        scope='Existing selected Mirage kernels and native vLLM controls establish no complete persistent model decoder or integrated persistent serving pipeline.'),
    source_sha256=sources)
(OUT/'handoff.json').write_text(json.dumps(result, indent=2)+'\n')
print(json.dumps({k: v for k, v in result.items() if k not in ('source_sha256', 'qwen')}, indent=2))
print('Qwen:', len(rows), result['qwen']['exact_pairs'], result['qwen']['active_bindings'])
