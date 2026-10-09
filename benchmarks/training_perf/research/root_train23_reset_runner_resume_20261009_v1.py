"""Bounded root-owned CPU44 canonical TRAIN23 snapshot reset with tree RSS guard."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import time
from root_ready_admissions_resume_20261009_v1 import H, sha, read, link, write

resource.setrlimit(resource.RLIMIT_AS, (128 * 2**20, 512 * 2**20))
prep_path = H / 'e2b-next-TRAIN23-reset-preparation-resume-20261008-v1.json'
prep = read(prep_path)
for key in ('source', 'prespec', 'source_proof'):
    assert sha(prep[key]['path']) == prep[key]['sha256']
assert not Path(prep['expected_reset_result']).exists()
log = H / 'e2b-next-TRAIN23-root-reset-runner-resume-20261009-v1.log'
receipt = H / 'e2b-next-TRAIN23-root-reset-runner-receipt-resume-20261009-v1.json'
assert not receipt.exists()
started = datetime.now(timezone.utc).isoformat()
began = time.monotonic()
peak = 0
violation = None


def descendants(pid):
    result = [pid]
    for current in result:
        try:
            children = Path(f'/proc/{current}/task/{current}/children').read_text().split()
            result.extend(int(child) for child in children)
        except (FileNotFoundError, ProcessLookupError):
            pass
    return result


def rss(pid):
    try:
        for line in Path(f'/proc/{pid}/status').read_text().splitlines():
            if line.startswith('VmRSS:'):
                return int(line.split()[1]) * 1024
    except (FileNotFoundError, ProcessLookupError):
        pass
    return 0


with log.open('x') as output:
    child = subprocess.Popen(prep['command'], stdout=output, stderr=subprocess.STDOUT,
                             start_new_session=True)
    while child.poll() is None:
        used = rss(os.getpid()) + sum(rss(pid) for pid in descendants(child.pid))
        peak = max(peak, used)
        if used > 512 * 2**20 or time.monotonic() - began > 210:
            violation = 'tree_plus_monitor_RSS' if used > 512 * 2**20 else 'wall210s'
            os.killpg(child.pid, signal.SIGKILL)
            break
        time.sleep(0.1)
    code = child.wait()
write(receipt, {'started_UTC': started, 'finished_UTC': datetime.now(timezone.utc).isoformat(),
                'preparation': link(prep_path), 'command': prep['command'],
                'exit_code': code, 'wall_seconds': time.monotonic() - began,
                'process_tree_plus_monitor_peak_RSS_bytes': peak,
                'resource_violation': violation, 'log': link(log),
                'GPU_calls': 0, 'CPU44_allocation_released': True,
                'reset_result': link(prep['expected_reset_result'])
                if Path(prep['expected_reset_result']).exists() else None})
print(receipt.read_text())
raise SystemExit(code if code >= 0 else 1)
