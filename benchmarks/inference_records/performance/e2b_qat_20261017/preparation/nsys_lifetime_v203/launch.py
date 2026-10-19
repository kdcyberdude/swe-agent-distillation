"""CPU lifetime proof: capture finishes early, application completes afterwards."""
import json
from pathlib import Path
import subprocess
import time

HERE = Path(__file__).resolve().parent
OUTPUT = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/nsys_lifetime_v203')

if __name__ == '__main__':
    OUTPUT.mkdir(exist_ok=False)
    command = ['docker', 'run', '--rm', '--pull=never', '--network=none', '--read-only',
        '--cap-drop=ALL', '--user=1000:1000', '--cpus=1', '--memory=512m', '--pids-limit=64',
        '--tmpfs', '/tmp:rw,nosuid,size=256m',
        '--mount', 'type=bind,src=/home/kd/.local/opt/nvidia/nsight-systems/2026.3.2,dst=/nsys,readonly',
        '--mount', f'type=bind,src={HERE},dst=/probe,readonly',
        '--mount', f'type=bind,src={OUTPUT},dst=/kaggle/working',
        '--entrypoint=/usr/bin/python3',
        'sha256:bfbd20c53bba1d3430fb1a1d554a254813d1b26d446b1ce53be1f8c175609399',
        '/probe/nsys_python.py', '-c', "import time; print('START', flush=True); time.sleep(4); print('DONE', flush=True)"]
    started = time.monotonic()
    result = subprocess.run(command, capture_output=True, text=True, timeout=40)
    records = {p.name: json.loads(p.read_text()) for p in (OUTPUT/'nsys_capture').glob('*.json')}
    passed = result.returncode == 0 and records['target_done.json']['at'] > records['profiler_done.json']['at'] and 'DONE' in (OUTPUT/'nsys_capture/native.log').read_text()
    receipt = dict(command=command, exit_code=result.returncode, wall_seconds=time.monotonic()-started,
        stdout=result.stdout, stderr=result.stderr, records=records, passed=passed)
    (HERE/'receipt.json').write_text(json.dumps(receipt, indent=2)+'\n')
    assert passed
    print(json.dumps(dict(passed=passed, wall_seconds=receipt['wall_seconds'])))
