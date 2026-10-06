"""Read-only cgroup RAM and selected GPU timeline for an exact owned capacity job."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import qatservicev90_eval_parent_support_v1 as p


def main():
    output = Path(sys.argv[1]).resolve()
    owner = json.loads((output / 'parent_owned_v1.json').read_text())
    manifest = json.loads((output / 'manifest.json').read_text())
    assert manifest['resource_request']['physical_gpu_indices'] == list(range(6))
    ops = p.Ops()
    current = p.identity(ops, owner['unit'], owner['allowed_cmdlines'], invocation=owner['invocation_id'])
    assert all(current[k] == owner[k] for k in ('main_pid', 'main_start_ticks', 'control_group'))
    cg = Path('/sys/fs/cgroup') / owner['control_group'].lstrip('/')
    path = output / 'parent_actual_cgroup_RAM_GPU_timeline_v1.jsonl'
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    started = time.monotonic()
    with os.fdopen(fd, 'w', buffering=1) as stream:
        while time.monotonic() - started < 4200:
            props = ops.show(owner['unit'])
            row = {'utc': datetime.now(timezone.utc).isoformat(),
                'elapsed_monitor_seconds': time.monotonic() - started,
                'unit': owner['unit'], 'original_main_pid': owner['main_pid'],
                'original_invocation_id': owner['invocation_id'], 'unit_properties': props}
            if props.get('ActiveState') not in ('active', 'activating', 'deactivating'):
                row['terminal'] = p.terminal_owned(ops, owner)
                stream.write(json.dumps(row) + '\n'); break
            assert props.get('InvocationID') == owner['invocation_id']
            for name in ('memory.current', 'memory.peak', 'memory.max', 'memory.swap.current', 'memory.events'):
                file = cg / name
                if file.exists(): row[name] = file.read_text().strip()
            result = subprocess.run(['nvidia-smi', '-i', '0,1,2,3,4,5',
                '--query-gpu=index,uuid,utilization.gpu,memory.used,memory.free',
                '--format=csv,noheader'], text=True, capture_output=True, timeout=8)
            row['selected_GPU_csv'] = result.stdout.strip()
            row['GPU_query_returncode'] = result.returncode
            stream.write(json.dumps(row) + '\n')
            time.sleep(15)
    print(json.dumps({'monitor_terminal': True, 'timeline': str(path)}), flush=True)


if __name__ == '__main__':
    main()
