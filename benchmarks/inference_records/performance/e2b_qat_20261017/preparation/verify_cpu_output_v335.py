"""Reproduce the profiler output failure in an owned CPU-only fixture."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

IMAGE = 'sha256:bfbd20c53bba1d3430fb1a1d554a254813d1b26d446b1ce53be1f8c175609399'
BINARY = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/CPU_stack_tool_v331/py-spy')
BINARY_SHA = 'e7c2de2dc54449ec88c086f1859555b4e34e63ccdcf3f8804496f9306cd44de6'
FIXTURE = '''import os, subprocess, time
p = subprocess.Popen(['/profiler', 'record', '--pid', str(os.getpid()),
    '--duration', '1', '--rate', '49', '--threads', '--nonblocking',
    '--format', 'speedscope', '--output', '/profiles/fixture.json'])
deadline = time.monotonic() + 8
while p.poll() is None and time.monotonic() < deadline:
    sum(range(10000))
if p.poll() is None:
    p.kill()
raise SystemExit(p.wait())
'''


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    assert hashlib.sha256(BINARY.read_bytes()).hexdigest() == BINARY_SHA
    rows = []
    for label, group in (('original', []), ('output_group', ['--group-add=' + str(os.getgid())])):
        directory = args.output / label
        directory.mkdir(mode=0o775)
        directory.chmod(0o775)
        assert directory.stat().st_uid != 0 and directory.stat().st_gid != 0
        argv = ['docker', 'run', '--rm', '--pull=never', '--runtime=runc',
            '--network=none', '--read-only', '--cap-drop=ALL', '--cap-add=SYS_PTRACE',
            '--user=0:0', '--cpus=1', '--memory=512m', '--memory-swap=512m',
            '--pids-limit=32', '--cpuset-cpus=' + str(min(os.sched_getaffinity(0))),
            '--tmpfs', '/tmp:rw,size=16m', '-e', 'CUDA_VISIBLE_DEVICES=',
            '-e', 'NVIDIA_VISIBLE_DEVICES=void',
            '--mount', f'type=bind,src={BINARY},dst=/profiler,readonly',
            '--mount', f'type=bind,src={directory},dst=/profiles',
            *group, '--entrypoint=python3', IMAGE, '-c', FIXTURE]
        result = subprocess.run(argv, capture_output=True, text=True, timeout=20)
        (directory / 'stdout.txt').write_text(result.stdout)
        (directory / 'stderr.txt').write_text(result.stderr)
        profile = directory / 'fixture.json'
        count = None
        if profile.exists():
            data = json.loads(profile.read_text())
            count = sum(len(p.get('samples', [])) for p in data['profiles'])
        rows.append(dict(label=label, command=argv, exit_code=result.returncode,
                         samples=count, profile_exists=profile.exists()))
    report = dict(rows=rows, binary_sha256=BINARY_SHA,
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  scope='Two one-second CPU-only owned private fixtures; no model, GPU, peer '
                        'namespace or changed capability. Only the output directory group differs.')
    (args.output / 'result.json').write_text(json.dumps(report, indent=2) + '\n')
    assert rows[0]['exit_code'] == 1 and not rows[0]['profile_exists']
    assert 'Permission denied' in (args.output / 'original/stderr.txt').read_text()
    assert rows[1]['exit_code'] == 0 and rows[1]['samples'] > 0
    print(json.dumps(dict(passed=True, samples=rows[1]['samples'])))
