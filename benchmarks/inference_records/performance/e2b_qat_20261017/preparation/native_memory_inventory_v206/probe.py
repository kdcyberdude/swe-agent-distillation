"""Bounded read-only PSS inventory inside the owned runtime's PID namespace."""
import json
from pathlib import Path
import sys
import time

parent = int(sys.argv[1])
started = time.monotonic()
rows, errors = [], []
fields = {'Rss', 'Pss', 'Private_Dirty', 'Private_Clean', 'Shared_Dirty', 'Anonymous', 'SwapPss'}
paths = sorted((p for p in Path('/proc').iterdir() if p.name.isdecimal()), key=lambda p: int(p.name))
for path in paths:
    if time.monotonic()-started > 8:
        break
    try:
        before = (path/'stat').read_text().rsplit(')', 1)[1].split()
        totals = {}
        for line in (path/'smaps_rollup').read_text().splitlines():
            key, _, value = line.partition(':')
            if key in fields:
                totals[key] = int(value.split()[0])*1024
        after = (path/'stat').read_text().rsplit(')', 1)[1].split()
        if before[19] != after[19]:
            raise ValueError('PID identity changed')
        rows.append(dict(pid=int(path.name), ppid=int(before[1]), start_ticks=before[19],
            role='ADK_parent' if int(path.name) == parent else 'direct_ADK_actor' if int(before[1]) == parent else 'other_runtime_process',
            comm=(path/'comm').read_text().strip(), totals=totals))
    except (OSError, ValueError) as error:
        errors.append(dict(pid=int(path.name), error=type(error).__name__))
print(json.dumps(dict(began=started, ended=time.monotonic(), observed_processes=len(paths),
    completed=len(rows)+len(errors) == len(paths), processes=rows, errors=errors,
    scope='One bounded warm-up-only read of process identities and smaps_rollup in the owned runtime PID namespace. No process variables, memory contents, prompts or verifier data; no signals or source mutations. PSS is proportional shared memory, not allocation attribution.')))
