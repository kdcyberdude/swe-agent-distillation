"""Bounded read-only owner and GPU sampling for the current parallel run."""
import json
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / 'grpo_workstation_lab'
sys.path.insert(0, str(LAB / 'orchestration'))
import qatservicev90_eval_parent_support_v1 as ownership

IDS = ('LONG32KSUMMARYACTOR2', 'LONG32KTRAINK6COLLECT1',
       'CONTROLLEDRESUM4090ACTOR1', 'CONTROLLEDRESUM4090PANEL2')
OUT = ROOT / 'workstation_campaign/parallel_continuation_after_engineering27_RAM_GPU_v4.jsonl'


def main():
    start = time.monotonic()
    ops = ownership.Ops()
    with OUT.open('x') as stream:
        while time.monotonic() - start < 7200:
            units = []
            for ident in IDS:
                path = LAB / 'experiments' / ident / 'parent_owned_v1.json'
                if not path.exists():
                    units.append({'id': ident, 'owner_receipt_present': False})
                    continue
                owner = json.loads(path.read_text())
                props = ops.show(owner['unit'])
                row = {'id': ident, 'original_owner': owner, 'properties': props}
                if props.get('ActiveState') in ('active', 'activating'):
                    current = ownership.identity(ops, owner['unit'], owner['allowed_cmdlines'],
                                                 invocation=owner['invocation_id'])
                    assert all(current[k] == owner[k] for k in
                               ('main_pid', 'main_start_ticks', 'control_group'))
                    cg = Path('/sys/fs/cgroup') / owner['control_group'].lstrip('/')
                    for name in ('memory.current', 'memory.peak', 'memory.max',
                                 'memory.swap.current', 'memory.events'):
                        row[name] = (cg / name).read_text().strip()
                else:
                    row['terminal'] = ownership.terminal_owned(ops, owner, props)
                units.append(row)
            gpu = subprocess.check_output(['nvidia-smi',
                '--query-gpu=index,uuid,utilization.gpu,memory.used,power.draw',
                '--format=csv,noheader'], text=True, timeout=8)
            sample = {'utc': datetime.now(timezone.utc).isoformat(),
                      'elapsed_monitor_seconds': time.monotonic() - start,
                      'units': units, 'gpu_csv': gpu,
                      'scope': 'Thirty-second snapshots of this continuation; sampling is not exact GPU duty or whole-campaign energy.'}
            stream.write(json.dumps(sample, allow_nan=False) + '\n')
            stream.flush()
            if all('terminal' in row for row in units):
                break
            time.sleep(30)
    print(json.dumps({'observer_terminal': True, 'path': str(OUT),
                      'elapsed_seconds': time.monotonic() - start}))


if __name__ == '__main__':
    main()
