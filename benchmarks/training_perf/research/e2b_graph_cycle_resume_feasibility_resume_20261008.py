"""CPU-only retained-prefix ledger; no imports of training or GPU frameworks."""
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
JOB = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs/e2b_decode_graph_fullcycle_resume_20261008_gpu0_v3'
RESULT = HERE / 'e2b-decode-graph-cycle-readout-resume-20261008-result-v1.json'


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def link(path):
    return {'path': str(path), 'sha256': sha(path)}


def audit():
    began = time.monotonic()
    assert len(os.sched_getaffinity(0)) <= 2
    retained = json.loads(RESULT.read_text())
    assert retained['status'] == 'PARTIAL_GRAPH_CYCLE_FAILURE_RETAINED'
    assert retained['optimizer_updates'] is None and not retained['complete_cycle_mechanics_supported']
    for path, digest in retained['evidence_sha256'].items():
        assert sha(path) == digest
    cycle = JOB / 'worker/cycle'
    packet = json.loads((cycle / 'runtime-packet.json').read_text())
    assert packet['learner_sequence_max'] == 8192
    identity = None
    records = []
    seen = set()
    for index in range(3):
        path = cycle / f'attempt{index}/e2b-episode.json'
        row = json.loads(path.read_text())
        assert row['attempt_index'] == index and row['seed'] == 731731 + index
        assert row['cycle_id'] == packet['cycle_id'] and row['reward'] == 0
        assert row['reset_observed'] is True and row['tool_attempt'] is True
        assert row['quality_qualification'] is False
        identity = row['actor_identity'] if identity is None else identity
        assert row['actor_identity'] == identity
        assert row['environment_reset_id'] not in seen
        seen.add(row['environment_reset_id'])
        assert len(row['segments']) == len(row['density_calls']) == len(row['request_token_counts']) <= 8
        calls = []
        for call, (segment, counts) in enumerate(zip(row['segments'], row['request_token_counts'])):
            prompt, generated = counts['input_tokens'], counts['output_tokens']
            total = len(segment['input_ids'])
            assert prompt + generated == total <= 32768 and 0 < generated <= 512
            assert segment['action_mask'] == [False] * prompt + [True] * generated
            assert all(type(x) is bool for x in segment['action_mask'])
            assert len(segment['old_logprobs']) == total
            assert all(x is None for x in segment['old_logprobs'][:prompt])
            assert all(math.isfinite(float(x)) for x in segment['old_logprobs'][prompt:])
            calls.append({'call_index': call, 'prompt_tokens': prompt, 'action_tokens': generated,
                          'full_learner_tokens': total, 'action_positions': [prompt, total],
                          'resum_segment_index': segment['resum_segment_index'],
                          'above_old_8192_guard': total > 8192})
        records.append({'attempt_index': index, 'seed': row['seed'], 'rollout_id': row['rollout_id'],
                        'record': link(path), 'reward': row['reward'], 'reward_source': row['reward_source'],
                        'snapshot_sha256': row['snapshot_sha256'], 'reset_id': row['environment_reset_id'],
                        'complete_episode_seconds': row['complete_episode_seconds'], 'calls': calls,
                        'call_count': len(calls), 'action_tokens': sum(c['action_tokens'] for c in calls),
                        'verification': row['verification'], 'direct_source_link_count': len(row['direct_source_sha256'])})
        del row
    checkpoint = Path(packet['checkpoint_identity']['path'])
    with checkpoint.open('rb') as stream:
        size = int.from_bytes(stream.read(8), 'little')
        header_raw = stream.read(size)
    assert hashlib.sha256(header_raw).hexdigest() == packet['checkpoint_identity']['header_sha256']
    header = json.loads(header_raw)
    language = ple = other = 0
    for name, tensor in header.items():
        if name == '__metadata__':
            continue
        size = tensor['data_offsets'][1] - tensor['data_offsets'][0]
        if 'embed_tokens_per_layer' in name:
            ple += size
        elif 'language_model' in name:
            language += size
        else:
            other += size
    cfg_path = ROOT / 'models/gemma-4-E2B-it/config.json'
    cfg = json.loads(cfg_path.read_text())['text_config']
    assert cfg['num_attention_heads'] == 8 and cfg['num_hidden_layers'] == 35
    geometry = []
    for tokens in (8192, 9568, 12288, 32768):
        matrix = 8 * tokens * tokens * 4
        geometry.append({'tokens': tokens, 'one_FP32_score_or_probability_bytes': matrix,
                         'three_matrix_scenario_bytes': 3 * matrix,
                         'four_matrix_stress_scenario_bytes': 4 * matrix,
                         'one_BF16_T_by_T_mask_bytes': 2 * tokens * tokens,
                         'one_FP32_T_by_T_mask_cast_bytes': 4 * tokens * tokens,
                         '35_BF16_hidden_boundary_shapes_bytes': 35 * tokens * 1536 * 2,
                         '35_BF16_PLE_shapes_bytes': 35 * tokens * 256 * 2,
                         'linear_shape_sums_are_not_measured_live_allocations': True})
    source_names = ('e2b_offpolicy_admission_v1.py', 'e2b_full_cycle_parent_v3.py',
                    'e2b_full_cycle_learner_v3.py', 'e2b_offpolicy_learner_v1.py',
                    'e2b-grpo-full-cycle-entry-v5.py', 'e2b_offpolicy_cycle_core_v1.py',
                    'e2b_offpolicy_cycle_core_v2.py', 'e2b_grpo_native_v2.py',
                    'e2b_grpo_native_v3.py', 'e2b_grpo_native_v5.py',
                    'e2b_attention_candidate_v2_integration.py',
                    'e2b_decode_graph_cycle_resources_v2_resume_20261008.py',
                    'e2b_decode_graph_cycle_worker_v2_resume_20261008.py',
                    'e2b_eight_step_collector_v2_resume_20261008.py')
    return {'schema': 'e2b_graph_cycle_retained_prefix_resource_ledger_v1',
            'strict_readout': link(RESULT), 'job_receipt': link(JOB / 'receipt.json'),
            'runtime_packet': link(cycle / 'runtime-packet.json'), 'records': records,
            'original_actor_epoch': identity, 'completed_attempts': 3,
            'pending_attempts': [{'attempt_index': i, 'seed': 731731 + i} for i in range(3, 6)],
            'calls': sum(r['call_count'] for r in records),
            'actions': sum(r['action_tokens'] for r in records),
            'maximum_full_learner_tokens': max(c['full_learner_tokens'] for r in records for c in r['calls']),
            'checkpoint_header_sha256': hashlib.sha256(header_raw).hexdigest(),
            'weight_payload_bytes': {'language_without_PLE': language, 'PLE': ple,
                                     'language_and_PLE': language + ple, 'other_checkpoint': other},
            'geometry_byte_scenarios': geometry, 'configuration': link(cfg_path),
            'source_sha256': {str(HERE / name): sha(HERE / name) for name in source_names},
            'optimizer_updates': None, 'learner_update_not_reached': True, 'quality_qualified': False,
            'GPU_or_HTTP_or_framework_calls': 0,
            'CPU': {'affinity': sorted(os.sched_getaffinity(0)),
                    'wall_seconds': time.monotonic() - began,
                    'maximum_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024}}


if __name__ == '__main__':
    print(json.dumps(audit(), indent=2, sort_keys=True))
