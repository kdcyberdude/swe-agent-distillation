"""QAT ADK campaign using one CPU-only preload parent and isolated task forks."""
import argparse
import inspect
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time

import inference_adk_qat_run as qat


def episode_command(helper, directory, task, seconds):
    return [sys.executable, str(helper), 'task', '--directory', str(directory),
        '--instance', task['instance_id'], '--episode-key', task.get('episode_key') or task['instance_id'],
        '--deadline', str(time.monotonic() + seconds)]


def stop_parent(name, directory):
    pid = json.loads((directory / 'fork_ready.json').read_text())['pid']
    if type(pid) is not int or pid <= 1:
        raise ValueError('Invalid owned preload-parent PID')
    subprocess.run(['docker', 'exec', name, 'kill', '-TERM', str(pid)], check=True, timeout=5)


def process_counters(pid):
    # Fields after the final ')' begin at field3 (state); comm may contain ')'.
    fields=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
    return dict(state=fields[0],minor_faults=int(fields[7]),major_faults=int(fields[9]),
        user_ticks=int(fields[11]),system_ticks=int(fields[12]),start_ticks=int(fields[19]),
        rss_bytes=int(fields[21])*os.sysconf('SC_PAGE_SIZE'))


def serving_counters(records,group):
    rows=[]
    for record in records:
        pid=record['pid']
        try:
            member=Path(f'/proc/{pid}/cgroup').read_text().strip().split('::',1)[1]
            if member!=group:raise ValueError('outside_owned_cgroup')
            row=process_counters(pid)
            if row['start_ticks']!=record['start_ticks']:raise ValueError('PID_reused')
            rows.append(dict(pid=pid,comm=record['comm'],main_CPUs=sorted(os.sched_getaffinity(pid)),**row))
        except (OSError,ValueError) as error:
            rows.append(dict(pid=pid,error=str(error)))
    return rows


def host_resources(name, directory, stop, limited):
    pid = subprocess.check_output(['docker', 'inspect', '-f', '{{.State.Pid}}', name], text=True).strip()
    relative = Path(f'/proc/{pid}/cgroup').read_text().strip().split('::', 1)[1]
    group = Path('/sys/fs/cgroup') / relative.lstrip('/')
    initial=directory/'server_processes.json'
    records=json.loads(initial.read_text())['processes'] if initial.exists() else []
    while not stop.is_set():
        metrics = directory / 'performance'
        if metrics.exists():
            row = dict(monotonic_ns=time.monotonic_ns(),
                cpu_stat=(group / 'cpu.stat').read_text(), cpu_max=(group / 'cpu.max').read_text(),
                cpuset=(group / 'cpuset.cpus.effective').read_text(),
                memory_current=int((group / 'memory.current').read_text()),
                memory_peak=int((group / 'memory.peak').read_text()),
                memory_stat=(group / 'memory.stat').read_text(),
                memory_max=(group / 'memory.max').read_text().strip(),
                memory_events=(group / 'memory.events').read_text(),
                memory_pressure=(group / 'memory.pressure').read_text(),
                io_pressure=(group / 'io.pressure').read_text(),
                free_disk_bytes=shutil.disk_usage(directory).free)
            row['host_process_CPU_ns']=time.process_time_ns()
            if records:
                row['serving_processes']=serving_counters(records,relative)
                row['CPU_ticks_per_second']=os.sysconf('SC_CLK_TCK')
            row['after_monotonic_ns']=time.monotonic_ns()
            with (metrics / 'host_resources.jsonl').open('a') as stream:
                stream.write(json.dumps(row) + '\n')
            if row['free_disk_bytes'] < 16 * 2**30:
                (directory / 'resource_stop.json').write_text(json.dumps(dict(
                    reason='Scratch disk reached16GiB safety margin', **row)) + '\n')
                limited.set()
                # A signal bypasses queued task requests on the RPC listener.
                stop_parent(name, directory)
                return
        stop.wait(2)


def with_fork_parent(original, campaign, selected, config, directory, worker, uuids):
    # The pinned benchmark supplies this closure; retain its normal deadline,
    # result accounting, per-episode isolation and evidence retention.
    closure = inspect.getclosurevars(worker).nonlocals
    if closure['directory'] != directory or closure['c']['model'] != qat.MODEL:
        raise ValueError('Unexpected official ADK worker closure')
    name = closure['name']
    if shutil.disk_usage(directory).free < 64 * 2**30:
        raise RuntimeError('Require64GiB scratch headroom before starting task workspaces')
    prepared = Path(worker.__globals__['__file__']).parent
    helper = prepared / 'fork_worker.py'
    original_cpus=os.sched_getaffinity(0)
    if config.get('observe_serving_cpu'):
        rows=[]
        for line in subprocess.check_output(['docker','top',name,'-eo','pid,comm'],text=True,timeout=10).splitlines()[1:]:
            raw_pid,comm=line.split(maxsplit=1);pid=int(raw_pid)
            try:rows.append(dict(pid=pid,comm=comm,**process_counters(pid)))
            except ProcessLookupError:continue
            except FileNotFoundError:continue
        if not rows:raise RuntimeError('No original serving processes observed')
        init_pid=int(subprocess.check_output(['docker','inspect','-f','{{.State.Pid}}',name],text=True,timeout=10))
        if init_pid not in {row['pid'] for row in rows}:raise RuntimeError('Serving CPU records do not contain the owned host PID')
        (directory/'server_processes.json').write_text(json.dumps(dict(processes=rows,
            container_init_host_PID=init_pid,
            scope='Owned Docker serving processes before ADK preload/tasks; per-process RSS overlaps shared pages.'),indent=2)+'\n')
    if config.get('isolate_actor_cpus'):
        cpus=sorted(original_cpus)
        topology=Path('/sys/devices/system/cpu')
        core_ids={(topology/f'cpu{cpu}/topology/physical_package_id').read_text().strip()+':'+
                  (topology/f'cpu{cpu}/topology/core_id').read_text().strip() for cpu in cpus}
        if len(cpus)!=24 or len(core_ids)!=24:
            raise ValueError('CPU isolation requires24 admitted distinct physical cores')
        config['actor_cpus']=cpus[12:]
        report=json.loads(subprocess.check_output(['docker','exec',name,'/opt/adk/bin/python',
            '/reproduction/fork_worker.py','isolate-serving','--cpus',*map(str,cpus[:12])],text=True,timeout=15))
        (directory/'server_cpu_affinity.json').write_text(json.dumps(report,indent=2)+'\n')
        (directory/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    old_command = worker.__globals__['episode_command']
    worker.__globals__['episode_command'] = lambda task, name, seconds: episode_command(helper, directory, task, seconds)
    command = ['docker', 'exec', name, '/opt/adk/bin/python', '/reproduction/fork_worker.py', 'serve',
        '--capacity', str(sum(config['selected_batches'])), '--seconds', str(config['minutes'] * 60 + 120)]
    stop = threading.Event()
    limited = threading.Event()
    thread = None
    with (directory / 'fork_server.log').open('w') as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        try:
            if config.get('isolate_actor_cpus'):
                os.sched_setaffinity(0,config['actor_cpus'])
                report.update(host_PID=os.getpid(),host_CPUs_before=sorted(original_cpus),
                    host_CPUs_during=sorted(os.sched_getaffinity(0)))
                (directory/'server_cpu_affinity.json').write_text(json.dumps(report,indent=2)+'\n')
            deadline = time.monotonic() + 120
            while not (directory / 'fork_ready.json').exists():
                if process.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError('CPU-only ADK preload parent did not become ready')
                time.sleep(.05)
            ready = json.loads((directory / 'fork_ready.json').read_text())
            if ready['threads'] != 1 or ready['cuda_initialized']:
                raise RuntimeError('Unsafe ADK preload parent')
            thread = threading.Thread(target=host_resources, args=(name, directory, stop, limited), daemon=True)
            thread.start()
            def bounded_worker(task, seconds):
                row = worker(task, seconds)
                row['stop_campaign'] = limited.is_set()
                return row
            result = original(campaign, selected, config, directory, bounded_worker, uuids)
            if limited.is_set():
                raise RuntimeError('ADK campaign stopped at its scratch disk safety margin')
            return result
        finally:
            if config.get('isolate_actor_cpus'):os.sched_setaffinity(0,original_cpus)
            stop.set()
            if thread:
                thread.join(timeout=5)
            worker.__globals__['episode_command'] = old_command
            if process.poll() is None and (directory / 'fork_ready.json').exists():
                stop_parent(name, directory)
            try:
                process.wait(timeout=12)
            except subprocess.TimeoutExpired:
                process.kill()  # The owning benchmark also removes its container.
                process.wait()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    original = qat.observe_campaign
    qat.observe_campaign = lambda *a: with_fork_parent(original, *a)
    try:
        qat.run(args)
    finally:
        location = args.output / 'campaign_location.json'
        if location.exists():
            directory = Path(json.loads(location.read_text())['directory'])
            records = Path(json.loads(args.spec.read_text())['records']) / directory.name
            records.mkdir(parents=True, exist_ok=True)
            for name in ('fork_server.log', 'fork_ready.json', 'resource_stop.json', 'server_cpu_affinity.json', 'server_processes.json'):
                if (directory / name).exists():
                    shutil.copyfile(directory / name, records / name)
