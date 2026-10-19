"""One bounded memory observation, with at least60 seconds before measurement."""
import hashlib
import json
from pathlib import Path
import subprocess
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
JOB = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/adk-e2b-qat-native-uni-nsys5-setup8-b128-w480-m120-20261018-v205'
IMAGE = 'sha256:bfbd20c53bba1d3430fb1a1d554a254813d1b26d446b1ce53be1f8c175609399'

if __name__ == '__main__':
    launch = json.loads((JOB/'launch.json').read_text())
    assert Path(f"/proc/{launch['pid']}/stat").exists() and not (JOB/'receipt.json').exists()
    run = Path(json.loads((JOB/'worker/campaign_location.json').read_text())['directory'])
    window = json.loads((run/'performance/window.json').read_text())
    now = time.monotonic()
    assert 240 <= now-window['campaign_start_monotonic'] and window['start_monotonic']-now >= 60
    processes = json.loads((run/'server_processes.json').read_text())
    parent = json.loads((run/'fork_ready.json').read_text())['pid']
    ids = subprocess.check_output(['docker', 'ps', '-q'], text=True).split()
    matches = []
    for identity in ids:
        info = json.loads(subprocess.check_output(['docker', 'inspect', identity], text=True))[0]
        if any(m['Destination'] == '/kaggle/working' and Path(m['Source']) == run for m in info['Mounts']):
            assert info['Image'] == IMAGE and info['State']['Pid'] == processes['container_init_host_PID']
            matches.append(identity)
    assert len(matches) == 1
    command = ['docker', 'run', '--rm', '--pull=never', '--network=none', '--read-only',
        '--cap-drop=ALL', '--cap-add=SYS_PTRACE', '--pid=container:'+matches[0],
        '--cpus=1', '--cpuset-cpus=46', '--memory=256m', '--pids-limit=64',
        '--mount', f'type=bind,src={HERE/"probe.py"},dst=/probe.py,readonly',
        '--entrypoint=/usr/bin/python3', IMAGE, '-B', '/probe.py', str(parent)]
    started = time.monotonic()
    result = subprocess.run(command, capture_output=True, text=True, timeout=25)
    receipt = dict(command=command, exit_code=result.returncode, stderr=result.stderr,
        wall_seconds=time.monotonic()-started, source_sha256=hashlib.sha256((HERE/'probe.py').read_bytes()).hexdigest(),
        measured_begin=window['start_monotonic'], began=started, ended=time.monotonic())
    with (HERE/'receipt.json').open('x') as stream:
        stream.write(json.dumps(receipt, indent=2)+'\n')
    assert result.returncode == 0 and receipt['ended'] < window['start_monotonic']-40
    summary = json.loads(result.stdout)
    with (HERE/'memory_inventory.json').open('x') as stream:
        stream.write(json.dumps(summary, indent=2)+'\n')
    print(json.dumps(dict(processes=len(summary['processes']), completed=summary['completed'],
        observation_seconds=summary['ended']-summary['began'], before_measurement_seconds=window['start_monotonic']-receipt['ended'])))
