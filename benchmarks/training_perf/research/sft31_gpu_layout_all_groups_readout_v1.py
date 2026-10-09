"""Independent stdlib readout of retained all60 layout/prepared checks only."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
JOBS = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs'
PLAN = HERE / 'sft31-gpu-layout-all-groups-probe-v1-plan.json'


def require(value, reason):
    if not value:
        raise ValueError(reason)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def detailed(job):
    receipt, launch, recipe, plan = [read(p) for p in (job/'receipt.json', job/'launch.json', job/'job.json', PLAN)]
    require(receipt['exit_code'] == 0 and receipt['reason'] == 'completed' and not receipt['timed_out'], 'No clean actual completion')
    report = read(job/'worker/all-groups-layout.json')
    records = [json.loads(line) for line in (job/'worker/checks.jsonl').read_text().splitlines()]
    index = report['physical_gpu']
    require(index in (3, 4) and recipe['gpus'] == launch['gpus'] == receipt['gpus'] == [index]
        and launch['uuids'] == [plan['allowed_GPUs'][str(index)]] and report['UUID'] == launch['uuids'][0], 'Selected GPU provenance differs')
    require(launch['job_sha256'] == sha(job/'job.json')
        and launch['source_sha256'] == recipe['source_sha256']
        and launch['environment']['CUDA_VISIBLE_DEVICES'] == report['UUID']
        and len(launch['cores']) == recipe['cpu_threads'] == recipe['worker_threads'] == 4, 'Executed recipe/CPU/UUID differs')
    require(report['plan_sha256'] == sha(PLAN) and report['source_sha256'] == plan['source_sha256']
        and recipe['source_sha256'] == dict(plan['source_sha256'], **{str(PLAN): sha(PLAN)}), 'Runtime plan/source admission differs')
    for path, digest in recipe['source_sha256'].items():
        require(sha(path) == digest, 'Retained executed source changed: ' + path)
    require(report['checks_sha256'] == sha(job/'worker/checks.jsonl') and records == report['records'], 'Append-only checks differ from final aggregate')
    require(report['schema'] == 'sft31_gpu_layout_all_groups_probe_v1'
        and report['status'] == 'all240_layout_prepared_byte_checks_passed'
        and report['layers'] == 60 and report['frozen_projections'] == 410 and report['group_checks'] == len(records) == 240, 'Incomplete original scope')
    count, total = 0, 0
    for expected, actual in zip(plan['groups'], records, strict=True):
        require(all(actual[key] == value for key, value in expected.items())
            and actual['prepared_hit_preserves_tensor_identity'] is True, 'Actual group/order/hit differs')
        n, k = actual['group_shape']
        shapes = {'q_layout': ('torch.int32', [k//8, n], n*k//2),
            'scale_layout': ('torch.bfloat16', [k//32, n], n*k//16),
            'q_prepared': ('torch.int32', [k//16, n*2], n*k//2),
            'scales_prepared': ('torch.bfloat16', [k//32, n], n*k//16)}
        tensors = dict(actual['layouts'], **actual['prepared'])
        require(set(tensors) == set(shapes), 'Missing original layout/prepared tensors')
        for name, (dtype, shape, size) in shapes.items():
            check = tensors[name]
            require(check['byte_exact'] is True and check['reference'] == check['candidate'], 'Raw digest/layout equality failed')
            value = check['reference']
            require(value['dtype'] == dtype and value['shape'] == shape and value['stride'] == [shape[1], 1]
                and value['bytes'] == size and len(value['sha256']) == 64
                and all(c in '0123456789abcdef' for c in value['sha256']), 'Original tensor axes/bytes/digest differs')
            count += 1
        total += n*k*9//16
    require(total == 16535715840 and count == 960, 'Wrong original byte/check denominator')
    before, after = report['cache_before_clear'], report['cache_after_clear']
    for arm in ('control', 'candidate'):
        require(before[arm]['native_repack_calls'] == 240 and before[arm]['native_forward_calls'] == 0
            and before[arm]['GPU_peak_layer_bytes'] == 306561024 and before[arm]['GPU_layer_transitions'] == 59
            and not before[arm]['CPU_prepared_mirror_enabled'] and before[arm]['CPU_prepared_bytes'] == 0,
            'Original prepared cache or no-forward scope differs')
        require(after[arm]['GPU_projection_entries'] == after[arm]['CPU_input_layout_bytes']
            == after[arm]['CPU_prepared_bytes'] == after[arm]['CPU_input_layout_entries'] == 0
            and not after[arm]['GPU_active_layers'], 'Original full clear incomplete')
    rows = before['rowmajor']
    require(before['control']['CPU_input_layout_hits'] == before['control']['CPU_input_layout_misses'] == 240
        and before['candidate']['CPU_input_layout_hits'] == before['candidate']['CPU_input_layout_misses'] == 0
        and rows['host_rowmajor_hits'] == rows['host_rowmajor_misses'] == 240
        and rows['GPU_layout_calls'] == 480 and rows['host_rowmajor_evictions'] == 59
        and rows['host_rowmajor_peak_bytes'] <= 306561024 and rows['cache_contains_CUDA_tensors'] is False
        and rows['logical_group_input_bytes'] == total*2
        and after['rowmajor']['host_rowmajor_bytes'] == after['rowmajor']['host_stem_entries'] == 0
        and after['rowmajor']['current_layer'] is None, 'Separate host-row cache scope/lifetime differs')
    resources = report['resources']
    require(resources['RSS_bytes'] <= 8*1024**3 and resources['NVML_total_bytes'] <= 3*1024**3
        and resources['torch_peak_allocated_bytes'] <= 2*1024**3 and resources['elapsed_seconds'] <= 285
        and receipt['wall_seconds'] <= 300 and 'Traceback' not in (job/'log.txt').read_text(), 'Resource/guardian completion failure')
    require(report['diagnostic_timing'] is True and report['training_quality'] is None
        and report['training_bandwidth'] is None, 'Diagnostic extrapolated into training')
    evidence = [Path(__file__), PLAN, job/'job.json', job/'launch.json', job/'receipt.json', job/'log.txt',
        job/'worker/checks.jsonl', job/'worker/all-groups-layout.json', HERE/'sft31-gpu-input-layout-quality-v1-independent-readout.json']
    return {'schema': 'sft31_gpu_layout_all_groups_independent_readout_v1', 'status': 'PASS_all240_retained_layout_and_prepared_checks',
        'job': str(job), 'GPU': index, 'UUID': report['UUID'], 'layers': 60, 'projection_specs': 410, 'groups': 240,
        'tensor_equality_checks': count, 'ordered_group_bytes_per_representation': total,
        'full_attention_repeated_K_groups': sum(len(g['group_stems']) == 3 and g['group_stems'][1] == g['group_stems'][2] for g in plan['groups']),
        'resource_and_clean_lifetime_pass': True, 'resources': resources, 'queue_wall_seconds': receipt['wall_seconds'],
        'retained_source_and_check_ledger_pass': True, 'prepared_hit_and_current_layer_lifetime_pass': True,
        'both_original_and_row_cache_full_clear': True,
        'excluded_hypothesis': 'An incorrect ordered axis/group/checkpoint layout or final prepared q/scales value for these410 projection specs under this synchronizing single-GPU diagnostic.',
        'not_excluded': ['Different actual whole-model activations/upstream gradients', 'FSDP/checkpoint saved-weight lifecycle or cross-stream race',
            'Schedule-dependent SDPA/reduction gradients', 'Incorrect current full-training quality'],
        'raw_array_scope': 'Actual equality checks and matching raw digests retained; original large weight arrays were not exported, so this reader validates the pinned executed checker/ledger rather than reloading raw arrays.',
        'quality_failure_preserved': {'status': 'PILOT_NLL_POINT_ESTIMATE_EXCEEDS_MARGIN', 'NLL_delta': .0368203299024894, 'margin': .01},
        'training_quality': None, 'training_bandwidth': None, 'performance_claim': False,
        'evidence_sha256': {str(p): sha(p) for p in evidence}}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--job', type=Path, default=JOBS/'sft31_gpu_layout_all_groups_gpu3_v1_r1')
    parser.add_argument('--output', type=Path, default=HERE/'sft31-gpu-layout-all-groups-v1-independent-readout.json')
    args = parser.parse_args()
    os.sched_setaffinity(0, {32, 33})
    began = time.monotonic()
    report = detailed(args.job.resolve())
    report['reader_resources'] = {'CPU_affinity': sorted(os.sched_getaffinity(0)), 'elapsed_seconds': time.monotonic()-began,
        'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024, 'Torch_imports': 0, 'GPU_calls': 0}
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False); stream.write('\n')
    print(json.dumps({'status': report['status'], 'checks': report['tensor_equality_checks'], 'output': str(args.output), 'sha256': sha(args.output)}))
