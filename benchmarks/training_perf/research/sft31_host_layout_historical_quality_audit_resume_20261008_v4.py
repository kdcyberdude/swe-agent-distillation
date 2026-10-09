"""Small retained-metadata audit; historical score comparison is not a matched timing pair."""
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
STEM = HERE / 'sft31-native-packed-backward-resume-20261008-host-layout-historical-quality-v4'
LABELS = ('sft31_six_varying_quality_native_v1_r6',
          'sft31_six_varying_quality_cached_v1_r6',
          'sft31_native_CPU_layout_hot7_six_control_resume_20261008_v1',
          'sft31_native_CPU_layout_hot7_six_retain_resume_20261008_v1')
SNAPSHOT_SHA = 'cf3e42bef594938fd104645cf31c4993a28a2aea435dcdf9073bbbf36ea53746'
PLAN_SHA = 'c33660c1e1f4a9e1754145996d5b6f5431b5e69b5f14f488c47c34f8865fe979'
REFERENCE_SHA = '61621758654b86f2e83873c65818fa5f333657a224199d538e9802e5a07d789b'
STATS_SHA = 'c0cf8454d238d2effac3463f88ac24d67de522e4b925950221b1c54468127693'
PROTOCOL_SHA = '96bcc43ae7e56a5e9dceb0bac98820e34f0c9e8206e5f7dfee20cd26367f4344'
PINS = {}


def require(value, message):
    if not value:
        raise ValueError(message)


def small_bytes(path, expected=None, limit=8 * 1024**2):
    path = Path(path)
    require(path.stat().st_size <= limit, 'Bounded metadata/source/fixture only')
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    require(expected is None or digest == expected, 'Retained pin changed: ' + str(path))
    PINS[str(path)] = digest
    return data


def read(path, expected=None):
    return json.loads(small_bytes(path, expected))


def write(suffix, value):
    path = Path(str(STEM) + suffix)
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write('\n')
    return path


def check_records(quality, fixture):
    examples = fixture['examples']
    require(len(examples) == 44 and fixture['format'] == 'sft_quality_eval_v1'
            and fixture['role'] == 'evaluation_only', 'Original heldout44 objective')
    for value in quality.values():
        records = [r for rank in value['per_rank'] for r in rank['records']]
        require(len(records) == 48 and sorted(r['evaluation_index'] for r in records) == list(range(48)),
                'All six original collective-compatible heldout calls')
        for r in records:
            index = r['evaluation_index']
            e = examples[0 if index >= 44 else index]
            require(r['rank'] == index % 6 and r['padding'] == (index >= 44)
                and r['example_id'] == e['example_id'] and r['instance_id'] == e['source']['instance_id']
                and r['repo'] == e['source']['repo'] and r['family'] == e['family']
                and r['physical_target_tokens'] == e['target_tokens']
                and r['target_tokens'] == (0 if index >= 44 else e['target_tokens'])
                and r['input_tokens'] == (0 if index >= 44 else len(e['input_ids']))
                and math.isfinite(r['nll_sum']) and r['nll_sum'] >= 0
                and (index < 44 or r['nll_sum'] == 0), 'Exact heldout source/mask/rank/padding record')
        real = [r for r in records if not r['padding']]
        require(abs(math.fsum(r['nll_sum'] for r in real) - value['score']['nll_sum']) < 1e-9,
                'Original final record aggregate')
        for repo, score in value['score']['per_repo'].items():
            rows = [r for r in real if r['repo'] == repo]
            require(sum(r['target_tokens'] for r in rows) == score['target_tokens']
                and abs(math.fsum(r['nll_sum'] for r in rows) - score['nll_sum']) < 1e-9,
                'Original per-repository score representation')


def main():
    began = time.monotonic()
    cap = 256 * 1024**2
    resource.setrlimit(resource.RLIMIT_AS, (cap, cap))
    require(os.sched_getaffinity(0) == {46} and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
            and all(os.environ.get(k) == '1' for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')),
            'Allocated CPU46/math1/empty CUDA')
    sys.dont_write_bytecode = True
    small_bytes(__file__)
    small_bytes(HERE / 'analyze_sft_quality_pair_v1.py', STATS_SHA)
    small_bytes(HERE / 'analyze_sft_quality_pair_v2.py', PROTOCOL_SHA)
    import analyze_sft_quality_pair_v1 as stats
    import analyze_sft_quality_pair_v2 as protocol
    write('-cost-decision-v1.json', {
        'created_utc': datetime.now(timezone.utc).isoformat(), 'CPU': 46, 'math_threads': 1,
        'AS_and_RSS_ceiling_bytes': cap, 'inner_seconds': 110, 'outer_seconds': 120,
        'GPU_Docker_framework_calls': 0, 'large_array_or_checkpoint_rehash': False,
        'decision': 'Check whether original44 score contracts permit diagnostic historical comparisons; retain original .01-nat margin. Global-best promotion remains held.',
        'statistics_cost': 'At most three original 10000-draw paired 23-repository bootstraps, seed7; no new model evaluation or training.',
        'risk': 'Historical comparison spans different boot and cache lifetime cohort, without training-seed replication. Resampling estimates heldout sampling uncertainty only.',
        'cheaper_evidence': 'Existing point gap already exceeds margin; source/record qualification is needed to interpret its scope and avoid changing criteria.'})
    plan = read(HERE / 'sft31-native-packed-backward-resume-20261008-host-layout-six-update-admitted-plan-v1.json', PLAN_SHA)
    reference = read(HERE / 'sft31-native-packed-backward-resume-20261008-host-layout-six-update-initial-reference-proof-v1.json', REFERENCE_SHA)
    historical = read(ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs' / LABELS[1] / 'sft31-six-quality-readout-v1.json')
    fresh = json.loads(small_bytes(HERE / 'sft31-native-packed-backward-resume-20261008-host-layout-six-update-readout-result-v1.json', limit=16 * 1024**2))
    require(historical['status'] == 'PILOT_NLL_NONINFERIORITY_SUPPORTED'
        and fresh['status'] == 'SIX_CHANGING_UPDATE_PAIR_ASSESSED', 'Existing strict original cohort qualification')
    fixture_path = plan['original_quality_policy']['fixture']
    items, derived = [], []
    for i, label in enumerate(LABELS):
        path = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs' / label
        item = {'path': path, **{k: read(path / name) for k, name in (
            ('job', 'job.json'), ('launch', 'launch.json'), ('receipt', 'receipt.json'),
            ('result', 'worker/result.json'), ('quality', 'worker/quality.json'))}}
        output_admitted = stats.completed(item)
        if i == 0:
            gate = historical['terminal_output_admission']
            proof = read(gate['path'], gate['sha256'])
            small_bytes(HERE / 'completed_sft_output_v1.py', gate['helper_sha256'])
            output_admitted = (proof['status'] == 'COMPLETE_MEASURED_OUTPUTS_PARENT_TEARDOWN_TIMEOUT'
                and proof['process_completed_normally'] is False and proof['worker_source_sha256'] == SNAPSHOT_SHA
                and proof['job'] == str(path) and proof['receipt'] == item['receipt']
                and item['receipt']['reason'] == 'timeout' and item['receipt']['timed_out'] is True
                and not item['receipt'].get('resource_violation'))
            for name in ('job.json', 'launch.json', 'receipt.json', 'worker/result.json', 'worker/quality.json'):
                require(PINS[str(path / name)] == proof['files_sha256'][str(path / name)], 'Exact earned timeout-output metadata identity')
        require(output_admitted and item['launch']['job_sha256'] == PINS[str(path / 'job.json')]
            and item['launch']['source_sha256'] == item['job']['source_sha256'], 'Actual dispatch/output-admission source identity')
        r, j = item['result'], item['job']
        require(r['source_sha256'] == SNAPSHOT_SHA and r['heldout_quality'] == item['quality'], 'Original SFT/quality output binding')
        small_bytes(path / 'sources' / j['source_sha256'][str(ROOT / 'benchmarks/training_perf/sft.py')], SNAPSHOT_SHA)
        for source, digest in reference['original_numerical_source_SHA256'].items():
            require(j['source_sha256'].get(source) == digest, 'Original numerical source map equality')
            small_bytes(path / 'sources' / digest, digest)
        fixture = read(path / 'sources' / j['source_sha256'][fixture_path], plan['original_quality_policy']['fixture_sha256'])
        check_records(item['quality'], fixture)
        stats.verify_quality(item['quality'])
        if i >= 2:
            require(j['command'] == plan['queue_templates'][label]['command']
                and j['source_sha256'].get(str(HERE / 'sft31-native-packed-backward-resume-20261008-host-layout-six-update-admitted-plan-v1.json')) == PLAN_SHA,
                'Actual outer entry/plan command, not invented direct launch')
            view = {**item, 'job': {**j, 'command': plan['worker_arguments']}}
        else:
            view = item
        derived.append(protocol.derive_protocol(view))
        items.append(item)
    require(all(d == derived[0] for d in derived), 'Original training/token/mask/order/heldout protocol')
    identity = ('model', 'model_path', 'model_config_sha256', 'checkpoint_header_sha256', 'checkpoint_bytes',
        'world_size', 'lora_rank', 'lora_alpha', 'precision', 'torch', 'transformers', 'attention', 'activation_storage',
        'checkpoint_cache', 'softmax', 'assignment', 'example_order', 'inputs_sha256', 'source_sha256', 'uuids')
    require(all(all(item['result'][key] == items[0]['result'][key] for key in identity) for item in items),
            'Original model/library/math/input identity metadata')
    initial = [r['initial_adapter_sha256'] for r in items[0]['result']['per_rank']]
    require(all([r['initial_adapter_sha256'] for r in x['result']['per_rank']] == initial for x in items), 'All6 original initial adapters')
    for item in items[2:]:
        require([r['records'] for r in item['quality']['initial']['per_rank']]
            == [r['records'] for r in items[1]['quality']['initial']['per_rank']], 'Fresh original initial record inheritance')
    require(plan['original_quality_policy']['margin_nats_per_token'] == .01
        and items[0]['job']['evaluation_budget']['quality_margin_nats_per_token'] == .01
        and items[1]['job']['evaluation_budget']['quality_margin_nats_per_token'] == .01, 'Original prospective margin')
    comparisons = {}
    for a, b, name in ((1, 3, 'fresh_mapped_vs_historical_selected'), (1, 2, 'fresh_hot7_vs_historical_selected'),
                       (0, 2, 'fresh_hot7_vs_historical_native')):
        qa, qb = [items[index]['quality']['update6']['score'] for index in (a, b)]
        result = stats.bootstrap(qa['per_repo'], qb['per_repo'], samples=10000, seed=7)
        delta = qb['nll'] - qa['nll']
        comparisons[name] = {'reference_job': LABELS[a], 'candidate_job': LABELS[b],
            'final_delta_nats_per_token': delta, 'point_within_original_margin': delta <= .01,
            'one_sided_upper95_within_original_margin': result['upper95_nats_per_token'] <= .01,
            'original_repository_bootstrap': result, 'fresh_matched_comparison': False}
    trajectories = {}
    for a, b in ((0, 1), (1, 2), (1, 3), (2, 3)):
        trajectories[LABELS[a] + '__' + LABELS[b]] = {
            'first_observed_reduced_gradient_hash_difference_repetition': 0,
            'loss_equal_by_rank_and_repetition': [[u['global_loss_contribution'] == v['global_loss_contribution']
                for u, v in zip(x['rows'], y['rows'])] for x, y in zip(items[a]['result']['per_rank'], items[b]['result']['per_rank'])],
            'reduced_gradient_hash_equal_by_rank_and_repetition': [[u['gradient_sha256'] == v['gradient_sha256']
                for u, v in zip(x['rows'], y['rows'])] for x, y in zip(items[a]['result']['per_rank'], items[b]['result']['per_rank'])]}
    require('torch' not in sys.modules, 'Source-only stdlib proof has no framework import')
    report = {'schema': 'original_retained_SFT_quality_contract_and_scope_audit_v1',
        'status': 'GLOBAL_BEST_HELD_LOCAL_PAIR_PASS_RETAINED', 'automatic_promotion': False,
        'source_and_metadata_pins': PINS, 'derived_original_protocol': derived[0], 'identical_runtime_result_fields': list(identity),
        'numerical_source_SHA256': reference['original_numerical_source_SHA256'], 'actual_all6_initial_adapter_SHA256': initial,
        'source_contract': {'original_worker': SNAPSHOT_SHA, 'seed': 7, 'TF32_BF16_FP16_reduced_precision_source_flags': False,
            'historical_actual_deterministic_flags_independently_recorded': False,
            'final_scorer': 'Exact original SFT FP32-before-softcap selected_logprobs with native eager attention/no-grad/eval/use_cacheFalse/state+CPU/CUDA/Python RNG preservation.',
            'fresh_initial_NLL': 'Inherited exact qualified original record/reference; equal aggregate is not independent fresh initial evaluation repeatability evidence.'},
        'historical_native_output_scope': {'actual_parent_C0': False, 'existing_earned_admission': historical['terminal_output_admission'],
            'reuse': 'Exact admission proof/helper and small metadata hashes verified. Original earned dense-state hashes retained without another dense rehash; no successful-parent or complete-pipeline claim.'},
        'cohort_changes': {'historical': 'No hot7/mapped wrapper; native mirror/none, selected gpu_only/layer.',
            'fresh': 'Both gpu_only/layer plus hot7 native lifetime. Candidate also mapped CPU input layouts. Original native final scorer methods restored at empty update boundary.',
            'boot_ids': [x['launch']['boot_id'] for x in items],
            'launch_driver_environment_cores_GPU_UUIDs_equal': all(all(x['launch'][k] == items[0]['launch'][k]
                for k in ('loaded_driver', 'environment', 'cores', 'gpus', 'uuids')) for x in items),
            'checkpoint_scope': reference['checkpoint_scope']},
        'historical_comparison': comparisons, 'retained_trajectory_diagnostics': trajectories,
        'causal_conclusion': 'Same represented initialization and forward losses through update1; reduced-gradient hashes differ already at warmup, including historical native-vs-selected. Later losses diverge. Retained reduced hashes cannot localize first pre-reduction divergence or establish independent rank failures. No evidence here attributes historical quality drift to mapped layout, hot7, driver reboot or SDPA nondeterminism.',
        'next_decision': 'Keep historical selected reference as quality target. Before global promotion, require a fresh earlier-selected control paired with mapped+hot7 under the original objective and .01 margin, or causally earned evidence resolving historical cohort difference. Continue held full-update profiling as provisional/local-pilot candidate evidence.',
        'limits': ['No new GPU quality/performance measurement.', 'No time-to-equivalent-quality speed claim when historical target is not reached.',
            'Repository bootstrap is holdout sampling uncertainty only; no variance across model training runs inferred.',
            'Existing strict state/lease/archive reports reused; no dense adapter/checkpoint/source-closure rehash repeated.'],
        'CPU': {'affinity': sorted(os.sched_getaffinity(0)), 'math_threads': 1, 'AS_cap_bytes': cap,
            'actual_VmHWM_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            'actual_seconds': time.monotonic() - began}, 'GPU_Docker_framework_calls': 0}
    output = write('-audit-result-v1.json', report)
    print(json.dumps({'output': str(output), 'status': report['status'], 'comparisons': comparisons, 'CPU': report['CPU']}))


if __name__ == '__main__':
    main()
