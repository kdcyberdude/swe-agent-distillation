"""Bind host CPU/memory decomposition and reused token-cap counts to the best screen."""
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import signal
import statistics

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
PRIOR=HERE/'native_MTP2_P32768_CG640_mem97_wm3_fd_v502_cache'
PREP=HERE/'current_MTP2_host_pressure_v644'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def counters(text):
    return {key:int(value) for key,value in (line.split() for line in text.splitlines())}


if __name__=='__main__':
    os.sched_setaffinity(0,{max(os.sched_getaffinity(0))})
    os.sched_setscheduler(0,os.SCHED_IDLE,os.sched_param(0))
    resource.setrlimit(resource.RLIMIT_AS,(512*2**20,512*2**20));signal.alarm(45)
    closed=read(PRIOR/'closed_audit_v502_cache.json');assert closed['valid_short_screen']
    run=Path(closed['run']);record=BASE/'runs_native_MTP2_P32768_CG640_mem97_wm3_fd_v502_cache'/run.name
    manifest=read(record/'hardware_artifact_manifest.json')
    inputs=[run/'performance/window.json',run/'performance/host_resources.jsonl']
    for path in inputs:
        assert sha(path)==manifest[str(path)]['sha256'] and path.stat().st_size==manifest[str(path)]['bytes']
    window=read(inputs[0]);samples=[]
    with inputs[1].open() as stream:
        for line in stream:
            row=json.loads(line)
            if window['start_monotonic']<=row['monotonic_ns']/1e9 and row['after_monotonic_ns']/1e9<=window['end_monotonic']:
                samples.append(row)
    first,last=samples[0],samples[-1]
    seconds=(last['monotonic_ns']-first['monotonic_ns'])/1e9
    before,after=counters(first['cpu_stat']),counters(last['cpu_stat'])
    delta={key:after[key]-value for key,value in before.items()};assert all(n>=0 for n in delta.values())
    cores={key:delta[key]/1e6/seconds for key in ('usage_usec','user_usec','system_usec')}
    assert math.isclose(cores['usage_usec'],closed['host']['average_cores'],rel_tol=1e-12)
    assert seconds==closed['host']['observed_seconds']
    ticks=first['CPU_ticks_per_second'];assert all(row['CPU_ticks_per_second']==ticks for row in samples)
    endpoints=[]
    for sample in (first,last):
        assert not any('error' in row for row in sample['serving_processes'])
        rows={(row['pid'],row['start_ticks']):row for row in sample['serving_processes']}
        assert len(rows)==len(sample['serving_processes']);endpoints.append(rows)
    assert endpoints[0].keys()==endpoints[1].keys()
    processes=[]
    for identity,start in endpoints[0].items():
        stop=endpoints[1][identity]
        assert start['comm']==stop['comm'] and start['main_CPUs']==stop['main_CPUs']
        user=(stop['user_ticks']-start['user_ticks'])/ticks/seconds
        system=(stop['system_ticks']-start['system_ticks'])/ticks/seconds
        assert min(user,system)>=0
        processes.append(dict(pid=identity[0],comm=start['comm'],average_cores=user+system,
            average_user_cores=user,average_system_cores=system,main_thread_CPUs=start['main_CPUs']))
    serving=sum(row['average_cores'] for row in processes)
    memory=[counters(row['memory_stat']) for row in samples]
    components={key:dict(mean_GiB=statistics.mean(row[key] for row in memory)/2**30,
        min_GiB=min(row[key] for row in memory)/2**30,max_GiB=max(row[key] for row in memory)/2**30)
        for key in ('anon','file','kernel','file_dirty','file_writeback','slab_reclaimable')}
    reclaim={key:memory[-1][key]-memory[0][key] for key in ('pgscan_direct','pgsteal_direct','pgfault','pgmajfault')}
    assert all(value>=0 for value in reclaim.values())
    workpath=PRIOR/'per_gpu_work_v502_cache.json';work=read(workpath);assert work['passed']
    steps=sum(row['fully_contained_steps'] for row in work['per_gpu'])
    at_cap=sum(row['admitted_token_budget']['steps_at_cap'] for row in work['per_gpu'])
    assert all(row['admitted_token_budget']['ceiling']==32768 for row in work['per_gpu'])
    result=dict(passed=True,diagnostic_only=True,interior_scrapes=len(samples),observed_seconds=seconds,
        average_cgroup_cores=cores,observed_serving_process_cores=serving,
        remaining_cgroup_cores=cores['usage_usec']-serving,serving_processes=processes,
        memory_components=components,reclaim_counters_delta=reclaim,
        physical_page_bytes=os.sysconf('SC_PAGE_SIZE'),
        original_host_pressure=closed['host']['pressure'],
        original_memory_max_events_delta=closed['host']['memory_events_last']['max']-closed['host']['memory_events_first']['max'],
        original_cpu_throttled_periods=closed['host']['throttled_periods'],
        original_cpuset=first['cpuset'].strip(),
        reused_scheduler_budget=dict(ceiling=32768,fully_contained_steps=steps,steps_at_cap=at_cap,
            percent_steps_at_cap=100*at_cap/steps,
            per_rank=[dict(rank=row['rank'],steps=row['fully_contained_steps'],**row['admitted_token_budget']) for row in work['per_gpu']]),
        input_sha256={str(path):sha(path) for path in [Path(__file__),*inputs,workpath,PRIOR/'closed_audit_v502_cache.json',record/'hardware_artifact_manifest.json']},
        scope='Same unprofiled best120second screen, fully interior cgroup observations. CPU ticks '
              'cover the16 original tracked serving processes; the remainder includes actors and '
              'all other cgroup processes, not actor-only attribution. Main-thread affinity does '
              'not establish every thread affinity. Memory components overlap in subcategories '
              'and cannot all be added. Reclaim/fault counters, PSI and CPU usage do not identify '
              'causes of the separately profiled gaps. Existing independent token-cap totals are '
              'reused, not new executed-work or waiting-demand estimates. No CPU setting, memory '
              'limit, token budget, serving policy, precision or quality criterion changes.')
    PREP.mkdir()
    with (PREP/'readout.json').open('x') as stream:stream.write(json.dumps(result,indent=2)+'\n')
    print(json.dumps({key:result[key] for key in ('passed','interior_scrapes','observed_seconds','average_cgroup_cores',
        'observed_serving_process_cores','remaining_cgroup_cores','memory_components','reclaim_counters_delta',
        'reused_scheduler_budget')},indent=2))
