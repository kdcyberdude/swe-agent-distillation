"""One read-only snapshot of the owned serving container's resource limits."""
import json
from pathlib import Path
import subprocess
import sys
import time

job = Path(sys.argv[1])
worker = job / 'worker'
run = Path(json.loads((worker / 'campaign_location.json').read_text())['directory'])
names = subprocess.check_output(['docker', 'ps', '-q'], text=True).split()
matches = []
for name in names:
    container = json.loads(subprocess.check_output(['docker', 'inspect', name], text=True))[0]
    if any(m['Destination'] == '/kaggle/working' and m['Source'] == str(run)
           for m in container['Mounts']):
        matches.append(container)
if len(matches) != 1:
    raise SystemExit('Owned serving container is no longer uniquely live')
pid = matches[0]['State']['Pid']
relative = next(line.split('::', 1)[1] for line in Path(f'/proc/{pid}/cgroup').read_text().splitlines()
                if line.startswith('0::'))
group = Path('/sys/fs/cgroup') / relative.lstrip('/')
launch_pid = json.loads((job / 'launch.json').read_text())['pid']
affinity = next(line.split(':', 1)[1].strip()
                for line in Path(f'/proc/{launch_pid}/status').read_text().splitlines()
                if line.startswith('Cpus_allowed_list:'))
row = dict(monotonic_ns=time.monotonic_ns(), container_pid=pid, worker_affinity=affinity,
           cpu_max=(group / 'cpu.max').read_text().strip(),
           container_effective_cpus=(group / 'cpuset.cpus.effective').read_text().strip(),
           cpu_stat={key: int(value) for key, value in
                     (line.split() for line in (group / 'cpu.stat').read_text().splitlines())},
           memory_current_bytes=int((group / 'memory.current').read_text()),
           memory_peak_bytes=int((group / 'memory.peak').read_text()))
with (worker / 'host_resource_snapshots.jsonl').open('a') as output:
    output.write(json.dumps(row) + '\n')
print(json.dumps(row))
