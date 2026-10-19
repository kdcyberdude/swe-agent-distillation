"""Retain the terminal V353 scratch-disk failure without a performance claim."""
import hashlib
import importlib.util
import json
from pathlib import Path
import resource
import shutil
import subprocess
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[5]
BASE = Path(__file__).resolve().parents[1]
PREP = BASE / 'preparation/mtp4_M32_query5_mem200_state14_v353'
sys.path.insert(0, str(ROOT / 'benchmarks/training_perf'))


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def copy(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        shutil.copyfile(source, target)
    assert sha(source) == sha(target)


def audit_run():
    manifest = read(PREP / 'job.json')
    job = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs' / manifest['label']
    receipt = read(job / 'receipt.json')
    assert receipt['exit_code'] == 1 and not receipt['timed_out']
    assert manifest == read(job / 'job.json')
    assert manifest['source_sha256'] == read(job / 'launch.json')['source_sha256']
    run = Path(read(job / 'worker/campaign_location.json')['directory'])
    record = BASE / 'runs_mtp4_M32_query5_mem200_state14_v353' / run.name
    record.mkdir(parents=True, exist_ok=True)
    for name in ('receipt.json', 'log.txt'):
        copy(job / name, record / name)
    for path in (job / 'worker').rglob('*'):
        if path.is_file():
            copy(path, record / 'worker' / path.relative_to(job / 'worker'))
    for name in ('resource_stop.json', 'server_processes.json', 'fork_ready.json', 'fork_server.log',
            'performance/window.json', 'performance/host_resources.jsonl'):
        if (run / name).exists():
            copy(run / name, record / name)
    for path, digest in manifest['source_sha256'].items():
        assert sha(Path(path)) == digest and sha(job / 'sources' / digest) == digest
    hardware = read(record / 'hardware_artifact_manifest.json')
    assert all(Path(path).stat().st_size == item['bytes'] and sha(Path(path)) == item['sha256']
        for path, item in hardware.items())
    window = read(run / 'performance/window.json')
    failure = read(job / 'worker/measurement_failure.json')
    stop = read(run / 'resource_stop.json')
    assert stop['reason'] == 'Scratch disk reached16GiB safety margin'
    assert stop['free_disk_bytes'] < 16 * 2**30
    assert window['measured_seconds'] == 0 and window['campaign_seconds'] < window['warmup_seconds']
    assert window['end_monotonic'] < window['start_monotonic']
    assert failure['campaign_error'] == 'RuntimeError: ADK campaign stopped at its scratch disk safety margin'
    assert failure['readout_error'] == 'ValueError: Campaign ended during warm-up; no measured interval'
    native = record / 'vllm_native_recovered.log'
    if not native.exists():
        log = run / 'tmp' / Path(read(record / 'server_config.json')['native_server_log_path']).name
        command = ['docker', 'run', '--rm', '--pull=never', '--runtime=runc', '--network=none',
            '--read-only', '--cap-drop=ALL', '--user=0:0', '--cpus=1', '--memory=128m',
            '-e', 'NVIDIA_VISIBLE_DEVICES=void', '-e', 'CUDA_VISIBLE_DEVICES=',
            '--mount', f'type=bind,src={log},dst=/native,readonly', '--entrypoint=/usr/bin/env',
            'sha256:bfbd20c53bba1d3430fb1a1d554a254813d1b26d446b1ce53be1f8c175609399']
        payload = subprocess.check_output(command + ['/bin/cat', '/native'], timeout=30)
        expected = subprocess.check_output(command + ['/usr/bin/sha256sum', '/native'], text=True, timeout=30).split()[0]
        assert hashlib.sha256(payload).hexdigest() == expected
        native.write_bytes(payload)
    policies = [json.loads(line[line.index('{'):]) for line in native.read_text().splitlines()
        if 'native_query5_reuse_policy' in line]
    spec = read(PREP / 'run_spec.json')
    assert len(policies) == len({row['pid'] for row in policies}) == 6
    for row in policies:
        assert row['default_enabled'] and row['eligible_capability'] == [12, 0]
        assert row['source_sha256'] == spec['prepared_sources_sha256']['inference_adk_qat_mtp_query5_worker.py']
        assert row['policy_source_sha256'] == spec['prepared_sources_sha256']['inference_adk_qat_query5_policy.py']
        assert row['helper_sha256'] == spec['prepared_sources_sha256']['inference_adk_qat_query5_tile.py']
    loader = importlib.util.spec_from_file_location('failed_v353_attempt_retention', BASE / 'preparation/retain_and_audit_v120.py')
    retention = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(retention)
    retention.RUN, retention.RECORD = run, record
    import retain_inference
    if 'actor_stderr.log' not in retain_inference.FILES:
        retain_inference.FILES += ('actor_stderr.log',)
    retention.main()
    summary = read(run / 'summary.json')
    episodes = read(record / 'episode_evidence_index.json')
    assert episodes['attempts'] == summary['attempted'] == 830
    assert summary['completed'] == 62 and summary['interrupted'] == 768 and summary['errors'] == 0
    result = dict(terminal_failure=True, exit_code=receipt['exit_code'], whole_job_seconds=receipt['wall_seconds'],
        reason=stop['reason'], free_disk_GiB_at_stop=stop['free_disk_bytes'] / 2**30,
        measured_seconds=0, campaign_seconds=window['campaign_seconds'],
        source_pins_verified=len(manifest['source_sha256']), hardware_artifacts_verified=len(hardware),
        attempts=episodes['attempts'], retained_snapshots=episodes['retained_snapshot_count'],
        six_actual_query5_startup_headers_verified=True, per_call_query5_selection_counts_available=False,
        MFU_qualified=False, task_quality_qualified=False, retry_admitted=False,
        source_sha256=sha(Path(__file__)),
        scope='Failed pre-measurement attempt retained with every original source/hardware hash, '
            'actual six-worker q5 startup policy,830 completed/partial attempts and context usage. '
            'No120s/600s performance interval exists; partial warmup work cannot qualify the goal. '
            'Existing scratch thresholds, original failure and runtime data remain intact.')
    with (PREP / 'failed_run_audit_v361.json').open('x') as stream:
        stream.write(json.dumps(result, indent=2) + '\n')
    copy(PREP / 'failed_run_audit_v361.json', record / 'failed_run_audit_v361.json')
    print(json.dumps(result))
    return SimpleNamespace(RUN=run, RECORD=record)


if __name__ == '__main__':
    resource.setrlimit(resource.RLIMIT_AS, (4 * 2**30, 4 * 2**30))
    audit = audit_run()
