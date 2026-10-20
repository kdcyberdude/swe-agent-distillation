"""Read-only45s CPU-process sample; stop at least30s before timed measurement."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

ROOT=Path(__file__).resolve().parents[5]
BASE=Path(__file__).resolve().parents[1]
PREP=BASE/'preparation/query3_warm_host_v502_cache'


def read(path):
    return json.loads(Path(path).read_text())


def main():
    PREP.mkdir(exist_ok=False)
    serving=BASE/'preparation/native_MTP2_query3_diag2_fd_v502_cache'
    spec,recipe=read(serving/'run_spec.json'),read(serving/'job.json')
    job=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/recipe['label']
    assert not (job/'receipt.json').exists()
    launch=read(job/'launch.json');os.kill(launch['pid'],0)
    runs=list((Path(spec['prepared'])/'runs').iterdir());assert len(runs)==1
    run=runs[0];window=read(run/'performance/window.json')
    start=window['start_monotonic'];now=time.monotonic()
    if start-now<45:
        (PREP/'not_sampled.json').write_text(json.dumps(dict(reason='Insufficient remaining warmup; never sample the measured window.',
            seconds_to_measurement=start-now,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2)+'\n')
        print('No CPU sample: preserve measurement isolation.');return
    info=read_json=subprocess.check_output(['docker','inspect','099ee68a1e15'],text=True)
    info=json.loads(read_json)[0]
    assert any(m['Source']==str(run) and m['Destination']=='/work' for m in info['Mounts'])
    group=Path('/sys/fs/cgroup')/Path('/proc',str(info['State']['Pid']),'cgroup').read_text().strip().split('::',1)[1].lstrip('/')
    assert info['Id'] in str(group)
    deadline=min(time.monotonic()+45,start-30)
    hz=os.sysconf('SC_CLK_TCK');page=os.sysconf('SC_PAGE_SIZE')
    rows=[]
    while time.monotonic()<deadline:
        before=time.monotonic();processes=[]
        cpu=dict(line.split() for line in (group/'cpu.stat').read_text().splitlines())
        pids=(group/'cgroup.procs').read_text().splitlines();assert len(pids)<=10000
        for value in pids:
            pid=int(value);directory=Path('/proc')/value
            try:
                stat=(directory/'stat').read_text();tail=stat[stat.rfind(')')+2:].split()
                comm=stat[stat.index('(')+1:stat.rfind(')')]
                command=(directory/'cmdline').read_bytes()
            except (FileNotFoundError,ProcessLookupError,PermissionError):
                continue
            category=('engine' if 'EngineCore' in comm else 'api' if 'APIServer' in comm or b'vllm.entrypoints' in command
                else 'fork_actor' if b'fork_worker' in command else 'server_parent' if b'runtime.py\x00serve' in command else 'other')
            processes.append(dict(pid=pid,start_ticks=int(tail[19]),cpu_ticks=int(tail[11])+int(tail[12]),
                RSS_bytes=int(tail[21])*page,threads=int(tail[17]),comm=comm,category=category))
        rows.append(dict(before_monotonic=before,after_monotonic=time.monotonic(),
            cgroup_usage_usec=int(cpu['usage_usec']),processes=processes))
        time.sleep(max(0,min(2,deadline-time.monotonic())))
    assert len(rows)>=2 and rows[-1]['after_monotonic']<=start-29
    totals={};tracked=0
    for left,right in zip(rows,rows[1:]):
        old={(p['pid'],p['start_ticks']):p for p in left['processes']}
        for p in right['processes']:
            prior=old.get((p['pid'],p['start_ticks']))
            if prior is not None:
                delta=(p['cpu_ticks']-prior['cpu_ticks'])/hz;assert delta>=0
                totals[p['category']]=totals.get(p['category'],0)+delta;tracked+=delta
    elapsed=rows[-1]['after_monotonic']-rows[0]['after_monotonic']
    cgroup_seconds=(rows[-1]['cgroup_usage_usec']-rows[0]['cgroup_usage_usec'])/1e6
    with (PREP/'samples.jsonl').open('x') as stream:
        for row in rows:stream.write(json.dumps(row)+'\n')
    result=dict(passed=True,samples=len(rows),elapsed_seconds=elapsed,category_CPU_seconds=totals,
        cgroup_CPU_seconds=cgroup_seconds,tracked_surviving_process_CPU_seconds=tracked,
        surviving_process_coverage=tracked/cgroup_seconds,seconds_before_measurement=start-rows[-1]['after_monotonic'],
        container=info['Id'],cgroup=str(group),job_label=recipe['label'],job_pid=launch['pid'],
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),GPU_work_submitted=False,
        scope='Warmup-only read-only process CPU sample on CPU26/SCHED_IDLE/ionice idle. No raw command lines or environment stored. '
              'CPU deltas include only identities surviving adjacent snapshots: short-lived/reaped work is missing. '
              'Cgroup total supplies coverage; categories are command-name heuristics. Not the timed window, a causal bottleneck proof or a speed forecast.')
    (PREP/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__':
    main()
