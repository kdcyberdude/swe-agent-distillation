"""Bounded CPU source/content preparation; does not issue a live GPU authority."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREFIX = 'baseline32k-small-grpo-cycle-'


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4*2**20), b''):
            value.update(block)
    return value.hexdigest()


def ref(path):
    path = Path(path)
    return dict(path=str(path), bytes=path.stat().st_size, sha256=sha(path))


def write(name, value):
    path = HERE/(PREFIX+name+'-v1.json')
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')
    return ref(path)


def prepare():
    boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    write('cost-revised', dict(decision='Establish a provisional genuine original K6 32K-cap GRPO cycle. '
        'Operation capacity is earned; original reward/update/reload behavior needs an actual cycle.',
        limits=dict(root_CPU=[45], root_RAM_GiB=2, root_seconds=180, root_read_bytes=13*2**30,
            max_admission_processes=9, admission_total_read_bytes=18*2**30,
            GPU_allocation=[0,2], exclusive_comparison_reservation=list(range(6)), GPU6_excluded=True,
            parent_seconds=3300, update_seconds=900, restore_seconds=180, episode_seconds=120,
            process_RAM_GiB=56, Docker_RAM_GiB=8, temporary_disk_GiB=8),
        numerical_qualified=False, pilot_quality_qualified=False, broader_quality_qualified=False,
        GPU_actions=0, current_boot_id=boot))
    began = time.monotonic()
    original_path = HERE/'e2b-grpo-eight-request-resume-20261008-packet-v1.json'
    original = json.loads(original_path.read_text())
    original_map = original['source_sha256']
    checked, read_bytes = {}, 0
    for name, expected in original_map.items():
        path = Path(name)
        before = path.stat()
        actual = sha(path)
        after = path.stat()
        assert actual == expected, 'Retained source changed: '+name
        assert (before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns,before.st_ctime_ns) == \
            (after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns,after.st_ctime_ns), 'Source changed during validation'
        checked[name] = actual
        read_bytes += before.st_size
        assert time.monotonic()-began < 180 and read_bytes < 13*2**30
    content = dict(schema='e2b_original_K6_current_content_root_join_v1', passed=True,
        current_boot_id=boot, immutable_full_hash_receipts=[])
    payload = []
    for label, path, expected in (
        ('model', Path(original['checkpoint_identity']['path']), original['full_checkpoint_sha256']),
        ('adapter', Path(original['initial_adapter']['path']), original['identity']['adapter_sha256']),
        ('interpreter', ROOT/'benchmarks/.venv/bin/python',
            '0e4ca7ffd8a50025d2079a52de7d2d149bb6b28405615404ff8aae1be2298c38')):
        stat = path.stat()
        actual = sha(path)
        after = path.stat()
        assert actual == expected and (stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns) == \
            (after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns,after.st_ctime_ns), 'Actual immutable content changed: '+label
        descriptor = dict(path=str(path), stat=[stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns], full_sha256=actual)
        if label == 'model':
            with path.open('rb') as stream:
                size = int.from_bytes(stream.read(8),'little')
                descriptor['header_sha256'] = hashlib.sha256(stream.read(size)).hexdigest()
            assert descriptor['header_sha256'] == original['checkpoint_identity']['header_sha256']
        if label in ('model','adapter'):
            content[label] = descriptor
        payload.append(dict(label=label,**descriptor))
        read_bytes += stat.st_size
        assert time.monotonic()-began < 180 and read_bytes < 13*2**30
    receipt = write('content-scan', dict(passed=True, current_boot_id=boot, files=payload,
        source_sha256=checked, actual_read_bytes=read_bytes, seconds=time.monotonic()-began,
        CPU=[45], GPU_calls=0, framework_imports=0))
    content['immutable_full_hash_receipts'] = [receipt]
    content_ref = write('content', content)
    jobs = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'
    evidence = {
        'attention_reference': ref(jobs/'baseline32k-small-grpo-retained-attention-FP32-reference-v1/worker/result.json'),
        'whole_policy_comparison': ref(jobs/'baseline32k-small-grpo-retained-VJP-v1/worker/result.json'),
        'whole_policy_ablation': ref(jobs/'baseline32k-small-grpo-retained-ablation-v1/worker/result.json'),
        'natural_long_capacity': ref(jobs/'baseline32k-small-grpo-long-capacity-v1/worker/result.json'),
        'original_task_grader': ref(ROOT/'benchmarks/results/training_perf/baseline32k-small-grpo-task31-grader-v2/result.json')}
    binding = dict(actor_arithmetic=original['identity']['arithmetic_mode'],
        learner_arithmetic='BF16_body_compact_FP32_sharedKV_attention_chunked_MLP_FP32_selected_head_baseline32k_v1',
        numerical_qualified=False, pilot_quality_qualified=False, broader_quality_qualified=False,
        whole_policy_strict_comparison_passed=False, original_actual_q_objective_retained=True,
        original_CPU_file_export_and_fresh_reload_retained=True, direct_P2P_reload_qualified=False,
        learner_sequence_max=32768, natural_lengths_recorded=True, evidence=evidence,
        counter_period_ns=100000000, counter_overhead_measured=False,
        allocated_GPU_indices=[0,2], allocated_dense_BF16_TF_s=374.7,
        full_hardware_dense_BF16_TF_s=1124.1)
    additions = [HERE/(PREFIX+'entry-v1.py'), HERE/(PREFIX+'learner-v1.py'), Path(__file__).resolve(),
        HERE/(PREFIX+'counters-v1.py'), HERE/'baseline32k-small-grpo-native-v1.py',
        HERE/'baseline32k-small-grpo-core-v1.py', HERE/'baseline32k-small-grpo-attention-v1.py',
        HERE/'baseline32k-small-sft-mlp-chunks-v1.py',
        HERE/'e2b-grpo-original-cycle-current-admission-prep-resume-20261011-helper-v1.py',
        HERE/'e2b-grpo-original-cycle-current-admission-prep-resume-20261011-preparation-v1.json',
        HERE/'e2b-grpo-original-cycle-learner-next-resume-20261011-report-v1.json',
        HERE/'e2b_next_TRAIN_collector_v2_resume_20261008.py',
        HERE/'e2b_next_TRAIN31_group_resume_20261009_v1.py',
        HERE/'e2b_next_TRAIN31_episode_resume_20261009_v1.py',
        HERE/'e2b_next_TRAIN31_image_alias_resume_20261009_v1.py',
        HERE/'baseline32k-small-grpo-task31-selection-v1.json',
        HERE/'e2b-next-TRAIN31-snapshot-reset-evidence-resume-20261009-v1.json',
        HERE/'e2b-next-TRAIN31-upstream-commit-resume-20261009-v1.json',
        HERE/'grpo-32k-context-resume-20261011-budget-fork-v1.py',
        HERE/'e2b_summary_visible_projection_resume_20261008.py',
        HERE/'baseline32k-grpo-pm100-collector-v1.cpp',
        HERE/'baseline32k-grpo-pm100-collector-v1-build/build-command.json',
        HERE/'baseline32k-grpo-pm100-collector-v1-build/baseline32k-grpo-pm100-collector-v1',
        HERE.parent/'telemetry.py', HERE.parent/'context_contract.json',
        Path('/home/kd/.local/opt/nvidia/nsight-compute/2026.3.1/host/target-linux-x64/libcupti.so.13.4'),
        Path('/home/kd/.local/opt/nvidia/nsight-compute/2026.3.1/target/linux-desktop-glibc_2_11_3-x64/libnvperf_host.so')]
    additions += [Path(value['path']) for value in evidence.values()]
    source_map = {**checked, str(original_path):sha(original_path)}
    for path in additions:
        source_map[str(path)] = sha(path)
    prep = write('preparation', dict(schema='baseline32k_small_GRPO_source_preparation_v1',
        source_sha256=source_map, original_packet=ref(original_path), baseline_binding=binding,
        current_content=content_ref, content_scan=receipt, dispatch_allowed=False,
        source_review_passed=False, task_number=31, task_id='fastapi_9425',
        learner_sequence_max=32768, parent_seconds=3300, update_seconds=900, restore_seconds=180))
    print(json.dumps(dict(preparation=prep,content=content_ref,source_count=len(source_map),read_bytes=read_bytes)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare', action='store_true')
    args = parser.parse_args()
    if args.prepare:
        prepare()
    else:
        print('{"default_off":true,"GPU_calls":0}')
