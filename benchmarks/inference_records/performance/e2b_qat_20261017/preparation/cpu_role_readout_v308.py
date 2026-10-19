"""Attribute only retained serving-process CPU ticks in the closed V291 window."""
import collections
import hashlib
import json
from pathlib import Path
import resource

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
PREP = HERE/'mtp4_mem95_uni_w480_m120_v291'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == '__main__':
    resource.setrlimit(resource.RLIMIT_AS,(256*2**20,256*2**20))
    closed = json.loads((PREP/'closed_audit.json').read_text())
    run = Path(closed['run'])
    record = BASE/'runs_mtp4_mem95_uni_v291'/run.name
    hardware = json.loads((record/'hardware_artifact_manifest.json').read_text())
    host = run/'performance/host_resources.jsonl'
    assert sha(host)==hardware[str(host)]['sha256']
    window = json.loads((run/'performance/window.json').read_text())
    samples = [row for line in host.open() for row in [json.loads(line)]
        if window['start_monotonic']<=row['monotonic_ns']/1e9<=window['end_monotonic']]
    first,last = samples[0],samples[-1]
    seconds = (last['monotonic_ns']-first['monotonic_ns'])/1e9
    assert seconds==closed['host']['observed_seconds']
    before,after = ({r['pid']:r for r in row['serving_processes']} for row in (first,last))
    initial = json.loads((record/'server_processes.json').read_text())
    initial_by_pid = {row['pid']:row for row in initial['processes']}
    assert set(before)==set(after)==set(initial_by_pid) and len(before)==16
    hz = first['CPU_ticks_per_second']
    assert hz==last['CPU_ticks_per_second'] and hz>0
    groups,details = collections.defaultdict(float),[]
    for pid,left in before.items():
        right = after[pid]
        assert left['start_ticks']==right['start_ticks']==initial_by_pid[pid]['start_ticks']
        assert left['comm']==right['comm']
        user = (right['user_ticks']-left['user_ticks'])/hz
        system = (right['system_ticks']-left['system_ticks'])/hz
        assert user>=0 and system>=0
        cores = (user+system)/seconds
        groups[left['comm']]+=cores
        details.append(dict(pid=pid,start_ticks=left['start_ticks'],comm=left['comm'],
            user_seconds=user,system_seconds=system,mean_cores=cores))
    stats = lambda row:{k:int(v) for k,v in (line.split() for line in row['cpu_stat'].splitlines())}
    total = (stats(last)['usage_usec']-stats(first)['usage_usec'])/1e6/seconds
    assert total==closed['host']['average_cores']
    serving = sum(groups.values())
    assert 0<=serving<=total
    result = dict(passed=True,observed_seconds=seconds,container_mean_cores=total,
        retained_serving_mean_cores=serving,retained_serving_by_comm=dict(groups),
        other_owned_container_mean_cores=total-serving,per_pid=details,
        CPU_ticks_per_second=hz,samples=len(samples),
        max_snapshot_read_ms=max((r['after_monotonic_ns']-r['monotonic_ns'])/1e6 for r in samples),
        source_sha256={str(p):sha(p) for p in (Path(__file__),host,record/'server_processes.json',PREP/'closed_audit.json')},
        scope='Same observed interior117.3s interval, not a boundary-extrapolated120s CPU integral. Exactly16 stable serving PIDs captured before ADK preload/tasks; CPU ticks include their threads. Residual is other owned-container work and may include actors, tools, grading or untracked children; it is not a per-stage attribution. Main-thread sampled state, wall waits, tokenizer self time and causal speedup are not inferred. Per-process RSS is not summed as physical memory. V291 remains unqualified because of its measured context failure.')
    with (PREP/'cpu_role_readout_v308.json').open('x') as stream:
        stream.write(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(passed=True,observed_seconds=seconds,container_mean_cores=total,
        serving_mean_cores=serving,serving_by_comm=dict(groups),other_container_cores=total-serving),indent=2))
