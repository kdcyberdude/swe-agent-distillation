"""Read aggregate smaps inside only the already owned runtime PID namespace."""
import bisect
import json
from pathlib import Path
import re
import sys
import time

parent=int(sys.argv[1])
if b'/reproduction/runtime.py' not in Path('/proc/1/cmdline').read_bytes():
    raise ValueError('Require the owned ADK runtime PID namespace')
header=re.compile(r'^([0-9a-f]+)-([0-9a-f]+)\s')


def stat(pid):
    f=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
    return dict(pid=pid,ppid=int(f[1]),start_ticks=int(f[19]),rss_bytes=int(f[21])*4096)


def smaps(pid):
    result=[];row=None
    for line in Path(f'/proc/{pid}/smaps').read_text().splitlines():
        match=header.match(line)
        if match:
            row=dict(begin=int(match[1],16),end=int(match[2],16),path=' '.join(line.split()[5:]))
            result.append(row)
        elif row is not None and ':' in line:
            key,value=line.split(':',1)
            if value.strip().endswith('kB'):row[key]=int(value.split()[0])*1024
    return result


def summarize(pid):
    before=stat(pid);maps=smaps(pid);after=stat(pid)
    if before['start_ticks']!=after['start_ticks']:raise ValueError('PID reused')
    keys=('Rss','Pss','Private_Dirty','Shared_Dirty','Anonymous','Private_Clean')
    totals={k:sum(r.get(k,0) for r in maps) for k in keys}
    inherited={k:0 for k in keys};new={k:0 for k in keys}
    for r in maps:
        target=inherited if (r['begin'],r['end']) in inherited_ranges else new
        for k in keys:target[k]+=r.get(k,0)
    return dict(identity=after,total=totals,matching_parent_VMA_ranges=inherited,other_VMA_ranges=new)


parent_before=stat(parent);parent_maps=smaps(parent)
inherited_ranges={(r['begin'],r['end']) for r in parent_maps}
actors=[]
for p in Path('/proc').iterdir():
    if not p.name.isdecimal():continue
    try:
        s=stat(int(p.name))
        if s['ppid']==parent:actors.append(s)
    except FileNotFoundError:continue
actors.sort(key=lambda r:r['rss_bytes'])
selected={r['pid'] for r in actors[-8:]}
selected.update(actors[int(i*(len(actors)-1)/15)]['pid'] for i in range(16) if actors)
records=[];exited=[]
for pid in sorted(selected):
    try:records.append(summarize(pid))
    except FileNotFoundError:exited.append(pid)
if stat(parent)['start_ticks']!=parent_before['start_ticks']:raise ValueError('Parent replaced')
print(json.dumps(dict(captured_unix=time.time(),parent=summarize(parent),actor_count=len(actors),
    actor_RSS_bytes=sorted(r['rss_bytes'] for r in actors),sampled=records,exited_during_observation=exited,
    scope='Read-only smaps sample of direct children of the identified ADK fork parent. PSS counts shared memory proportionally; matching VMA address ranges suggest inherited mappings but do not prove which Python allocation caused copy-on-write. No actor memory, variables, prompts or verifier contents are read or emitted; no signals or source changes.')))
