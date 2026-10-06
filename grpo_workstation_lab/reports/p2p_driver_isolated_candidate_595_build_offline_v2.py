"""Single authorized CPU-only modules build; no installation or module loading."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'grpo_workstation_lab/research/p2p_driver_isolated_candidate_595_08b4e9b50253_v1'
SOURCE = BASE / 'source'


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def create(path, row):
    with path.open('x') as stream: json.dump(row, stream, indent=2, sort_keys=True); stream.write('\n')


def main():
    manifest_path = BASE / 'source_manifest_v1.json'
    assert sha(manifest_path) == '15e0199643d979354659c4fb5bb6f22c6d8c1e1bc28073c67332b74fd9bca7c2'
    manifest = json.loads(manifest_path.read_text())
    assert manifest['source_commit'] == '08b4e9b50253652a4beb784215fc045248d2eb1d'
    assert subprocess.check_output(['uname', '-r'], text=True).strip() == '6.8.0-51-generic'
    for row in manifest['files']: assert sha(SOURCE / row['relative_path']) == row['sha256']
    for command in ('taskset', 'make', 'gcc', 'g++', 'ld', 'ar', 'objcopy', 'modinfo'):
        assert shutil.which(command), 'Missing prerequisite: ' + command
    cpus = sorted(os.sched_getaffinity(0))[:4]; assert cpus
    tmp = BASE / 'tmp_v2'; tmp.mkdir(mode=0o700)
    argv = ['taskset', '-c', ','.join(map(str, cpus)), 'make', '-j4', 'modules',
            'KERNEL_UNAME=6.8.0-51-generic', 'CC=/usr/bin/gcc', 'CXX=/usr/bin/g++', 'LDFLAGS=']
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1', TMPDIR=str(tmp), MAKEFLAGS='', MFLAGS='')
    env.pop('IGNORE_CC_MISMATCH', None)
    contract = {'kind': 'p2p_driver_isolated_candidate_595_offline_build_v2',
        'source_manifest': {'path': str(manifest_path), 'sha256': sha(manifest_path)},
        'build_source': {'path': str(Path(__file__)), 'sha256': sha(Path(__file__))},
        'argv': argv, 'cwd': str(SOURCE), 'CPU_affinity': cpus, 'parallel_jobs_limit': 4,
        'environment_overrides': {key: env[key] for key in ('CUDA_VISIBLE_DEVICES', 'PYTHONDONTWRITEBYTECODE', 'TMPDIR', 'MAKEFLAGS', 'MFLAGS')},
        'compiler_mismatch_bypass': False, 'timeout_seconds': 1800,
        'GPU_queries': 0, 'GPU_contexts': 0, 'driver_installations': 0, 'module_operations': 0,
        'boot_or_firmware_or_user_library_changes': 0}
    create(BASE / 'build_started_v2.json', {**contract, 'UTC': datetime.now(timezone.utc).isoformat()})
    begin = time.monotonic(); timed_out = False
    stdout_path, stderr_path = BASE / 'build_v2.stdout', BASE / 'build_v2.stderr'
    with stdout_path.open('xb') as stdout, stderr_path.open('xb') as stderr:
        process = subprocess.Popen(argv, cwd=SOURCE, env=env, stdout=stdout, stderr=stderr, start_new_session=True)
        try:
            returncode = process.wait(timeout=1800)
        except subprocess.TimeoutExpired:
            timed_out = True; returncode = None
            os.killpg(process.pid, signal.SIGTERM)
            try: process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL); process.wait(timeout=10)
    modules = []
    for path in sorted((SOURCE / 'kernel-open').glob('*.ko')):
        info = subprocess.run(['modinfo', str(path)], capture_output=True, text=True, timeout=10, check=False)
        modules.append({'path': str(path), 'sha256': sha(path), 'bytes': path.stat().st_size,
                        'modinfo_returncode': info.returncode, 'modinfo_stdout': info.stdout, 'modinfo_stderr': info.stderr})
    unchanged = all(sha(SOURCE / row['relative_path']) == row['sha256'] for row in manifest['files'])
    result = {**contract, 'status': 'offline_build_pass' if returncode == 0 and modules and unchanged else 'offline_build_failed',
        'UTC': datetime.now(timezone.utc).isoformat(), 'returncode': returncode, 'timed_out': timed_out,
        'elapsed_seconds': time.monotonic() - begin, 'original_source_files_unchanged': unchanged,
        'stdout': {'path': str(stdout_path), 'sha256': sha(stdout_path)},
        'stderr': {'path': str(stderr_path), 'sha256': sha(stderr_path)}, 'modules': modules,
        'patched_driver_loaded_or_measured': False, 'runtime_load_qualified': False, 'project_speedup_measured': False}
    create(BASE / 'build_result_v2.json', result)
    print(json.dumps({'status': result['status'], 'returncode': returncode, 'elapsed_seconds': result['elapsed_seconds'],
                      'modules_built': len(modules), 'source_unchanged': unchanged}), flush=True)


if __name__ == '__main__': main()
