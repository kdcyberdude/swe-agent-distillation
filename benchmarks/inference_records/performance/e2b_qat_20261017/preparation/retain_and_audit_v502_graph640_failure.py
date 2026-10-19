"""Retain the failed graph screen without relaxing the successful-screen audit."""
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
PREP = BASE/'preparation/graph640_v502_cache'
sys.path.insert(0, str(ROOT/'benchmarks/training_perf'))
from inference_adk_qat_readout import step_work


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def copy(source, target):
    if target.exists():
        assert sha(source) == sha(target)
    else:
        shutil.copyfile(source, target)


if __name__ == '__main__':
    resource.setrlimit(resource.RLIMIT_AS, (4*2**30, 4*2**30))
    manifest = read(PREP/'job.json')
    job = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/manifest['label']
    receipt, launch = read(job/'receipt.json'), read(job/'launch.json')
    assert receipt['exit_code'] == 1 and not receipt['timed_out']
    assert read(job/'job.json') == manifest
    assert launch['source_sha256'] == manifest['source_sha256']
    for digest in manifest['source_sha256'].values():
        assert sha(job/'sources'/digest) == digest
    measurement = read(job/'worker/measurement.json')
    assert 'Too many open files' in measurement['campaign_error']
    run = Path(read(job/'worker/campaign_location.json')['directory'])
    record = BASE/'runs_graph640_v502_cache'/run.name
    record.mkdir(parents=True, exist_ok=True)
    for name in ('receipt.json', 'log.txt', 'launch.json', 'job.json'):
        copy(job/name, record/name)
    for name in ('completion.json', 'measurement.json', 'provenance.json'):
        copy(job/'worker'/name, record/name)
    native = run/'tmp'/Path(read(record/'server_config.json')['native_server_log_path']).name
    command = ['docker', 'run', '--rm', '--pull=never', '--runtime=runc', '--network=none',
        '--read-only', '--cap-drop=ALL', '--user=0:0', '--cpus=1', '--memory=128m',
        '-e', 'NVIDIA_VISIBLE_DEVICES=void', '--entrypoint=/usr/bin/env',
        '--mount', f'type=bind,src={native},dst=/native,readonly',
        'sha256:bfbd20c53bba1d3430fb1a1d554a254813d1b26d446b1ce53be1f8c175609399']
    payload = subprocess.check_output(command+['/bin/cat', '/native'], timeout=30)
    assert hashlib.sha256(payload).hexdigest() == subprocess.check_output(
        command+['/usr/bin/sha256sum', '/native'], text=True, timeout=30).split()[0]
    target = record/'vllm_native_recovered.log'
    if target.exists():
        assert target.read_bytes() == payload
    else:
        with target.open('xb') as stream:
            stream.write(payload)
    startup = read(PREP/'live_startup_observation.json')
    assert hashlib.sha256(payload[:startup['prefix_bytes_read']]).hexdigest() == startup['prefix_sha256']
    module_spec = importlib.util.spec_from_file_location('retention_v120', BASE/'preparation/retain_and_audit_v120.py')
    retention = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(retention)
    retention.RUN, retention.RECORD = run, record
    import retain_inference
    if 'actor_stderr.log' not in retain_inference.FILES:
        retain_inference.FILES += ('actor_stderr.log',)
    retention.main()
    hardware = read(record/'hardware_artifact_manifest.json')
    for path, value in hardware.items():
        assert Path(path).stat().st_size == value['bytes'] and sha(Path(path)) == value['sha256']
    window = read(run/'performance/window.json')
    assert window['end_monotonic']-window['start_monotonic'] == 120 and window['warmup_seconds'] == 480
    fresh = step_work(run, window['start_monotonic'], window['end_monotonic'])
    assert fresh == measurement['step_work'] and fresh['valid']
    result = dict(retention_and_work_checks_passed=True, valid_short_screen=False,
        failure=measurement['campaign_error'], receipt=receipt,
        source_pins_verified=len(manifest['source_sha256']), hardware_artifacts_verified=len(hardware),
        step_work=fresh, native_log_sha256=sha(target), live_startup_prefix_verified=True,
        initialization_failure=read(PREP/'descriptor_exhaustion_diagnostic.json'),
        episode_evidence=read(record/'episode_evidence_index.json'),
        context_occupancy=read(record/'context_occupancy_audit.json'),
        measurement_sha256=sha(record/'measurement.json'), source_sha256=sha(Path(__file__)),
        scope='Failed campaign retained including partial/empty initialization attempts. Native measured work is conserved, but 125 missing actor lanes invalidate a controlled graph comparison. No successful-screen, quality, sustained MFU or causal graph-speed verdict.')
    with (PREP/'closed_failure_audit_graph640_v502_cache.json').open('x') as stream:
        stream.write(json.dumps(result, indent=2)+'\n')
    audit = SimpleNamespace(RUN=run, RECORD=record)
    print(json.dumps(dict(retained=True, valid_short_screen=False,
        attempts=result['episode_evidence']['attempts'], snapshots=result['episode_evidence']['retained_snapshot_count'])))
