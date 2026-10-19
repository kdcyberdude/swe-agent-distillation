"""Independent terminal full-corpus audit for the current MTP4 serving policy."""
import argparse
import hashlib
import json
from pathlib import Path
import runpy
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'benchmarks/inference_records/performance/e2b_qat_20261017'
PREP = BASE / 'preparation/quality_MTP4_M32_query5_v411'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text())


def run(output):
    output.mkdir(parents=True)
    gpu = read(PREP / 'job.json')
    job = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs' / gpu['label']
    receipt = read(job / 'receipt.json')
    assert receipt['exit_code'] == 0 and not receipt['timed_out']
    # Every source snapshot and complete/partial functional output is already
    # retained by the GPU runner. Add the now-terminal receipt and driver log.
    run_dir = Path(read(job / 'worker/campaign_location.json')['directory'])
    spec = read(PREP / 'run_spec.json')
    record = Path(spec['records']) / run_dir.name
    for name in ('receipt.json', 'log.txt'):
        shutil.copyfile(job / name, record / name)
    namespace = runpy.run_path(str(BASE / 'preparation/audit_mtp4_quality_v413.py'))
    result = namespace['audit'](job)
    native = record / 'vllm_native.log'
    if not native.exists():
        original = run_dir / 'tmp' / Path(read(record / 'server_config.json')['native_server_log_path']).name
        command = ['docker', 'run', '--rm', '--pull=never', '--runtime=runc', '--network=none',
            '--read-only', '--cap-drop=ALL', '--cpus=1', '--memory=128m', '--pids-limit=32',
            '-e', 'CUDA_VISIBLE_DEVICES=', '-e', 'NVIDIA_VISIBLE_DEVICES=void',
            '--mount', f'type=bind,src={original},dst=/native,readonly', '--entrypoint=/bin/cat',
            spec['image_id'], '/native']
        payload = subprocess.check_output(command, timeout=30)
        native = record / 'vllm_native_recovered.log'
        if native.exists():
            assert native.read_bytes() == payload
        else:
            with native.open('xb') as stream:
                stream.write(payload)
    policies = {}
    for kind in ('native_prefill_reuse_policy', 'native_query5_reuse_policy'):
        values = [json.loads(line[line.index('{'):]) for line in native.read_text().splitlines() if kind in line]
        assert len(values) == len({r['pid'] for r in values}) == 6
        policies[kind] = values
    for row in policies['native_prefill_reuse_policy']:
        assert row['default_enabled'] and row['query_tile'] == 32
        assert row['source_sha256'] == spec['prepared_sources_sha256']['inference_adk_qat_prefill_worker.py']
    for row in policies['native_query5_reuse_policy']:
        assert row['default_enabled'] and row['eligible_capability'] == [12, 0]
        assert row['source_sha256'] == spec['prepared_sources_sha256']['inference_adk_qat_mtp_query5_worker.py']
        assert row['policy_source_sha256'] == spec['prepared_sources_sha256']['inference_adk_qat_query5_policy.py']
        assert row['helper_sha256'] == spec['prepared_sources_sha256']['inference_adk_qat_query5_tile.py']
    result.update(whole_job_seconds=receipt['wall_seconds'], actual_startup_headers=policies,
        native_log_sha256=sha(native), source_sha256=sha(Path(__file__)),
        limitations='Full original functional proxies and current paired uncertainty only. Startup '
            'headers prove source installation, not final q5 selection counts. No ADK actor/bootstrap '
            'execution, ADK task accuracy, continuous600s timing or MFU qualification.')
    for target in (PREP / 'closed_audit_v413.json', record / 'closed_audit_v413.json', output / 'completion.json'):
        with target.open('x') as stream:
            stream.write(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: result[k] for k in ('passed', 'examples', 'scores', 'paired_quality_passed', 'whole_job_seconds')}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args().output)
