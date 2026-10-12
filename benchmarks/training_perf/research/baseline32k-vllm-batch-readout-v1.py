"""CPU-only retained vLLM inference evidence; no actor or training launch."""
import argparse
import collections
import hashlib
import json
import math
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
E = ROOT / 'grpo_workstation_lab/experiments/RESUMHEADPP1M2CACHE11A'
J = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs'


def distribution(values):
    values = sorted(values)
    return dict(count=len(values), minimum=min(values), median=statistics.median(values),
                p90=values[int(.9 * (len(values)-1))], maximum=max(values)) if values else None


def run():
    evidence = {}
    def read(path):
        stat = path.stat()
        assert 0 < stat.st_size <= 2**21
        raw = path.read_bytes()
        assert len(raw) == stat.st_size and path.stat() == stat
        evidence[str(path)] = dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
        return json.loads(raw)

    result = read(E / 'startup-parent-result-v1.json')
    pair = read(E / 'native-M2-first-two/result.json')
    closure = read(E / 'native-M2/native-closure.json')['native_metadata_closure']
    assert result['request_capture']['HTTP_pair'] == pair
    assert result['request_capture']['native_metadata_closure'] == closure
    assert closure['concurrent_two_committed_rows_observed'] is True
    native = {row['native_token_density_binding']['native_request_id']: row for row in closure['requests']}
    rows = [read(path) for path in sorted((E / 'capture').glob('worker-*json'))]
    steps = collections.defaultdict(list)
    positions = collections.defaultdict(set)
    for row in rows:
        binding = native[row['native_request_id']]['native_token_density_binding']
        position = row['position']
        assert position not in positions[row['native_request_id']]
        positions[row['native_request_id']].add(position)
        assert row['pid'] == 444333 and row['prompt_token_count'] == 2626
        assert row['native_M2_seed'] == native[row['native_request_id']]['seed']
        assert row['sampled_token_id'] == binding['generated_token_ids'][position]
        assert math.isfinite(row['sampling_logprob'])
        assert row['sampling_logprob'] == binding['sampling_logprobs'][position]
        assert row['density_basis'] == 'neutral_raw_equals_sampling'
        steps[row['native_M2_sampler_step']].append(row)
    for request_id, row in native.items():
        assert positions[request_id] == set(range(row['native_token_density_binding']['sampled_token_count']))
    assert all(len(group) == group[0]['native_batch_rows'] for group in steps.values())
    assert sorted(steps) == list(range(min(steps), max(steps)+1))

    heads = [read(path) for path in sorted((E / 'capture').glob('current-head-worker-*json'))]
    commits = collections.defaultdict(list)
    for row in heads:
        assert row['invocation_id'] == result['owner']['invocation_id']
        assert row['raw_logits_bytes_unchanged'] is True
        commits[row['native_request_id']].append((row['position'], row['time_ns']))
    cadence = []
    for request_id, values in commits.items():
        values.sort()
        assert [position for position, _ in values] == sorted(positions[request_id])
        cadence.append(dict(seed=native[request_id]['seed'], committed_rows=len(values),
            span_seconds=(values[-1][1]-values[0][1])*1e-9,
            cadence_ms=distribution([(b[1]-a[1])*1e-6 for a,b in zip(values,values[1:])]),
            scope='CPU wall timestamps after full-head current-q validation and hashes; includes observers and waits; not CUDA decode events'))
    completion_tokens = sum(row['completion_tokens'] for row in pair['rows'])
    assert completion_tokens == len(rows) == len(heads)
    small = read(HERE / 'e2b-grpo-B1-unprofiled-readout-resume-20261011-result-v1.json')
    failed = read(J / 'grpo31_original_native_M2_decode_profile_resume_20261011_v1/receipt.json')
    failure = read(ROOT / 'grpo_workstation_lab/experiments/RESUMHEADPP1PROFILE11A/startup-parent-failure-v1.json')
    assert failed['exit_code'] == 1 and 'no original POST attempted' in failure['error']
    return dict(schema='baseline32k_vllm_retained_batch_evidence_v1',
        large=dict(model='Gemma4 31B native QAT W4/BF16, BASE TP1 on GPU0 RTX5090',
            prompt_tokens_each=2626, combined_cap=32768, completion_tokens=completion_tokens,
            requested_output_each=2048, actual_request_count=2, original_K6_attempts_covered=[0,1],
            makespan_seconds=pair['host_cohort_makespan_seconds'],
            aggregate_output_tokens_per_second=completion_tokens/pair['host_cohort_makespan_seconds'],
            request_scope='two concurrent HTTP requests, including prefill, sampling, native CURRENT/head/q observers and durable finishes; excludes model startup, tools, rewards and learner',
            sampled_step_count=len(steps), sampled_step_batch_histogram=dict(collections.Counter(len(v) for v in steps.values())),
            mean_sampled_rows_per_step=completion_tokens/len(steps),
            sampled_row_M2_fraction=sum(len(v) for v in steps.values() if len(v)==2)/completion_tokens,
            actual_q_finite_and_retained_token_join_verified=True, native_current_commit_cadence=cadence,
            actual_KV_pool_bytes=4831838208, simultaneous_full_32K_M2_capacity_qualified=False,
            pure_prefill_ms=None, pure_decode_ms=None, actual_device_gap_ms=None,
            observer_overhead_ms=None, head_hash_CPU_duration_ms=None,
            numerical_qualified=False, pilot_training_quality_qualified=False, broader_quality_qualified=False,
            sustained_600s_qualified=False, comparable_speedup=None),
        small=dict(native=small['arms']['native'], rejected_candidate=small['arms']['candidate'],
            measured_pair_ratio=small['measured_request_throughput_ratio'],
            comparable_gain=False, scope='retained original graph1 single-request pair with native head/q observers; natural stopping produces different output lengths; not dense32K or full GRPO'),
        failed_profile=dict(queue_seconds=failed['wall_seconds'], error=failure['error'], POST_attempts=0,
            native_decode_events=0, owned_cleanup_verified=failure['terminal_cleanup_verified']),
        MFU=None, DRAM_bandwidth=None, PCIe_bandwidth=None, board_energy=None,
        whole_GRPO_cycle_qualified=False, useful_training_updates=0,
        bottleneck_decision='The host committed-output cadence is about49ms and native sampling is mostly M2. Device model dispatch versus sampler/head/q-copy/hash/wait attribution is missing; no hardware ceiling established. Preserve observer contracts and measure before fusion.',
        evidence=evidence, metadata_bytes_read=sum(row['bytes'] for row in evidence.values()),
        no_GPU_or_framework_imports=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--read-retained', action='store_true')
    args = parser.parse_args()
    if args.read_retained:
        print(json.dumps(run(), indent=2, allow_nan=False))
    else:
        print('DEFAULT_OFF_RETAINED_METADATA_ONLY')
