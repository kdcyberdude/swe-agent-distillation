"""CPU-only validation of the installed profiler inside the pinned ADK image."""
import hashlib
import json
from pathlib import Path
import subprocess
import time

HERE = Path(__file__).resolve().parent
TOOL = Path('/home/kd/.local/opt/nvidia/nsight-systems/2026.3.2')
OUTPUT = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/nsys_preflight_v202')
IMAGE = 'sha256:bfbd20c53bba1d3430fb1a1d554a254813d1b26d446b1ce53be1f8c175609399'


if __name__ == '__main__':
    OUTPUT.mkdir(exist_ok=False)
    base = ['docker', 'run', '--rm', '--pull=never', '--network=none',
        '--read-only', '--cap-drop=ALL', '--user=1000:1000', '--cpus=1', '--memory=512m',
        '--pids-limit=64', '--tmpfs', '/tmp:rw,nosuid,size=256m',
        '--mount', f'type=bind,src={TOOL},dst=/nsys,readonly',
        '--mount', f'type=bind,src={OUTPUT},dst=/trace',
        '--entrypoint=/nsys/bin/nsys', IMAGE]
    target = "from pathlib import Path; import time; print('TARGET_START', time.monotonic(), flush=True); time.sleep(4); Path('/trace/target_done').write_text(str(time.monotonic())); print('TARGET_DONE', time.monotonic(), flush=True)"
    cases = [['--version'], ['profile', '--trace=none', '--sample=none',
        '--cpuctxsw=none', '--duration=1', '--kill=none', '--wait=primary',
        '--discard-environment=true', '--output=/trace/cpu',
        '/usr/bin/python3', '-u', '-c', target]]
    receipts = []
    for arguments in cases:
        command = base + arguments
        started = time.monotonic()
        result = subprocess.run(command, text=True, capture_output=True, timeout=45)
        receipts.append(dict(command=command, exit_code=result.returncode,
            wall_seconds=time.monotonic()-started, stdout=result.stdout, stderr=result.stderr))
        (HERE/'receipt.json').write_text(json.dumps(dict(cases=receipts,
            source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()), indent=2)+'\n')
        if result.returncode:
            raise RuntimeError('Profiler preflight failed; retained receipt records the failure')
    assert (OUTPUT/'target_done').exists() and receipts[-1]['wall_seconds'] >= 4
    print(json.dumps(dict(passed=True, output=str(OUTPUT), wall_seconds=receipts[-1]['wall_seconds'])))
