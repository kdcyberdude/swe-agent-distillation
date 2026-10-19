"""Observe the owned control without imposing a diagnostic abort threshold."""
import datetime
import json
import os
from pathlib import Path
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
JOB = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs/adk-e2b-qat-native-after-firmware-setup8-b128-w480-m120-20261018-v182'
launch = json.loads((JOB / 'launch.json').read_text())
pid = launch['pid']
if launch['boot_id'] != Path('/proc/sys/kernel/random/boot_id').read_text().strip():
    raise ValueError('Different boot from the owned benchmark')
process = Path(f'/proc/{pid}/stat')
identity = process.read_text().rsplit(')', 1)[1].split()[19]
deadline = datetime.datetime.fromisoformat(launch['started_utc']).timestamp() + 1830
os.sched_setaffinity(0, {46, 47})
with (HERE / 'passive_health.jsonl').open('x') as stream:
    while time.time() < deadline and process.exists():
        try:
            if process.read_text().rsplit(')', 1)[1].split()[19] != identity:
                break
        except FileNotFoundError:
            break
        sample = dict(unix=time.time(), owned_pid=pid, policy='Observe only; never signal the workload')
        sample['nvme'] = {dev: (Path('/sys/class/nvme') / dev / 'state').read_text().strip()
                          for dev in ('nvme0', 'nvme1')}
        sample['temperatures_mC'] = {}
        for hwmon in Path('/sys/class/hwmon').glob('hwmon*'):
            name = (hwmon / 'name').read_text().strip()
            if name not in ('k10temp', 'nvme'):
                continue
            for sensor in hwmon.glob('temp*_input'):
                sample['temperatures_mC'][str(sensor.resolve())] = int(sensor.read_text())
        stream.write(json.dumps(sample) + '\n'); stream.flush()
        time.sleep(5)
print(json.dumps(dict(owned_pid=pid, observation_complete=True)), flush=True)
