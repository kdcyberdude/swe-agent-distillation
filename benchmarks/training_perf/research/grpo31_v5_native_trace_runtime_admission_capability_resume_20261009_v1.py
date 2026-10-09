"""Default-off, CPU-only registered-NVTX/systemd survival capability probe."""
from __future__ import annotations
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import signal
import sqlite3
import subprocess
import time

ROOT = Path(__file__).resolve().parents[3]
SELF = Path(__file__).resolve()
NSYS = Path('/opt/nvidia/nsight-systems/2025.6.3/target-linux-x64/nsys')
PYTHON = ROOT/'benchmarks/.venv/bin/python'
PARENT = ROOT/'grpo_workstation_lab/orchestration/qatservicev90_eval_parent_support_v1.py'
LEASE = ROOT/'grpo_workstation_lab/orchestration/lease_run.py'
DOMAIN = 'grpo31_native_trace_CPU_capability'
WINDOW = 'CPU_CAPABILITY_WINDOW'
FILE_LIMIT = 16*2**20
OBSERVED_ARTIFACT_STOP = 64*2**20


def require(test, message):
    if not test:
        raise ValueError(message)


def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, sort_keys=True)


def inherited_parent():
    """Compile only unchanged generic original helpers, without importing the lab."""
    namespace = dict(Path=Path, ROOT=ROOT, os=os, re=re, signal=signal,
                     subprocess=subprocess, time=time,
                     INVOCATION=re.compile(r'[0-9a-f]{32}'),
                     RETURNED_UNIT=re.compile(r'Running as unit: ([A-Za-z0-9_.-]+); invocation ID: ([0-9a-f]{32})'))
    for path, names in [(PARENT, {'command_line','Ops','identity','_returned_invocation'}),
                        (LEASE, {'systemd_command'})]:
        tree=ast.parse(path.read_text())
        nodes=[node for node in tree.body if isinstance(node,(ast.FunctionDef,ast.ClassDef)) and node.name in names]
        require({node.name for node in nodes} == names, 'Exact original generic parent helper set')
        future=ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0)
        exec(compile(ast.fix_missing_locations(ast.Module(body=[future,*nodes],type_ignores=[])),str(path),'exec'),namespace)
    return namespace


def profile_argv(mode, output, admission):
    require(mode in ('range64','duration30'), 'Two bounded capability cases only')
    return [str(NSYS),'profile','--session-new='+admission['session_prefix']+'_'+mode,
        '--trace=nvtx','--sample=none','--backtrace=none','--cpuctxsw=none',
        '--capture-range=nvtx','--nvtx-capture='+WINDOW+'@'+DOMAIN,
        '--capture-range-end=stop','--kill=none','--wait=all','--duration=30',
        '--gpu-metrics-devices=none','--trace-fork-before-exec=false',
        '--stats=false','--export=none','--force-overwrite=false',
        '--output='+str(output/'trace'),str(PYTHON),str(SELF),
        '--app',mode,'--admission',admission['admission_path'],'--output',str(output)]


def validate(plan):
    require(plan['schema']=='grpo31_v5_native_trace_CPU_capability_admission_v1'
        and plan['root_authorized_once'] is True and plan['no_training_or_GPU_allocation'] is True
        and plan['CPU_affinity']==[46] and plan['modes']==['range64','duration30']
        and plan['duration_seconds']==30 and plan['max_actions']==64
        and plan['unit_RAM_limit_bytes']==512*2**20
        and plan['unit_runtime_seconds']==50 and plan['unit_stop_seconds']==5
        and plan['per_file_limit_bytes']==FILE_LIMIT
        and plan['artifact_stop_threshold_bytes']==OBSERVED_ARTIFACT_STOP,
        'Exact bounded CPU-only capability authority')
    require(re.fullmatch(r'grpo31tracecpu[a-z0-9]{8,40}',plan['session_prefix']), 'Fresh exact probe session namespace')
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='', 'No application CUDA visibility')
    require(sorted(os.sched_getaffinity(0))==[46], 'One root-assigned CPU')
    for path,digest in plan['source_sha256'].items():
        source=Path(path)
        require(source.stat().st_size<2**20 and hashlib.sha256(source.read_bytes()).hexdigest()==digest,
                'Frozen compact source closure')
    require(str(SELF) in plan['source_sha256'] and str(PARENT) in plan['source_sha256']
            and str(LEASE) in plan['source_sha256'], 'Probe and exact parent source authority')


def application(mode, output, plan):
    validate(plan)
    require(output==Path(plan['artifact_root']).resolve()/mode,'Exact original toy application output')
    unit='grpo-lab-'+plan['session_prefix']+'-'+mode+'.service'
    require(unit in Path('/proc/self/cgroup').read_text() and os.environ.get('INVOCATION_ID'), 'Actual owned CPU probe cgroup')
    resource.setrlimit(resource.RLIMIT_FSIZE,(FILE_LIMIT,FILE_LIMIT))
    import nvtx
    require(nvtx.enabled(), 'Registered NVTX actually enabled')
    original=dict(pid=os.getpid(),start_ticks=int(Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]),
                  invocation_id=os.environ['INVOCATION_ID'],cgroup=Path('/proc/self/cgroup').read_text())
    write(output/'app-start.json',original)
    began=time.monotonic()
    while not (output/'parent-ready.json').exists():
        require(time.monotonic()-began<10, 'Bounded original parent ownership handshake')
        time.sleep(.05)
    handle=nvtx.start_range(WINDOW,domain=DOMAIN)
    began=time.monotonic_ns()
    write(output/'window-start.json',dict(original,window_started_ns=began))
    if mode=='range64':
        for action in range(64):
            nvtx.mark('CAPABILITY_ACTION',domain=DOMAIN,payload=action)
            time.sleep(.001)
        nvtx.end_range(handle)
        time.sleep(1)
    else:
        while time.monotonic_ns()-began < 32*10**9:
            nvtx.mark('CAPABILITY_ACTION',domain=DOMAIN,payload=0)
            time.sleep(.1)
    nvtx.mark('CAPABILITY_AFTER_STOP',domain=DOMAIN)
    write(output/'app-after-stop.json',dict(original,elapsed_from_window_seconds=(time.monotonic_ns()-began)/1e9))
    observed=time.monotonic()
    while not (output/'parent-survival-verified.json').exists():
        require(time.monotonic()-observed<5, 'Bounded parent survival verification')
        time.sleep(.05)
    if mode=='duration30':
        nvtx.end_range(handle)
    write(output/'app-terminal.json',dict(original,status='NORMAL_APPLICATION_COMPLETION'))


def report(path, mode):
    with sqlite3.connect('file:'+str(path)+'?mode=ro',uri=True) as db:
        rows=db.execute('SELECT coalesce(s.value,n.text),n.start FROM NVTX_EVENTS n LEFT JOIN StringIds s ON n.textId=s.id').fetchall()
    actions=[start for name,start in rows if name=='CAPABILITY_ACTION']
    require(actions and not any(name=='CAPABILITY_AFTER_STOP' for name,_ in rows), 'Actual capture excludes continuing application marker')
    elapsed=(max(actions)-min(actions))/1e9
    require((mode=='range64' and len(actions)<=64 and elapsed<2)
            or (mode=='duration30' and 28<=elapsed<=31), 'Actual recorded cap, not file existence')
    return dict(action_events=len(actions),recorded_action_span_seconds=elapsed,after_stop_marker_recorded=False)


def run(plan):
    validate(plan)
    resource.setrlimit(resource.RLIMIT_AS,(512*2**20,512*2**20))
    resource.setrlimit(resource.RLIMIT_FSIZE,(FILE_LIMIT,FILE_LIMIT))
    require(plan['nsys_binary_path']==str(NSYS) and NSYS.is_file() and os.access(NSYS,os.X_OK), 'Installed reviewed executable path')
    root=Path(plan['artifact_root']).resolve()
    require(root.is_relative_to(ROOT/'benchmarks/results/training_perf') and not root.exists(), 'Fresh private probe artifacts')
    root.mkdir(mode=0o700)
    helpers=inherited_parent();ops=helpers['Ops']();results=[]
    for mode in plan['modes']:
        output=root/mode;output.mkdir(mode=0o700);temporary=output/'temporary';temporary.mkdir(mode=0o700)
        unit='grpo-lab-'+plan['session_prefix']+'-'+mode+'.service'
        command=profile_argv(mode,output,plan)
        manifest=dict(id=plan['session_prefix']+'-'+mode,command=command,
            resource_request=dict(artifact_root=str(output),timeout_seconds=50,timeout_stop_seconds=5,
                cpu_threads=1,host_ram_peak_gib_estimate=.5,host_ram_reserve_gib=0))
        launch=helpers['systemd_command'](manifest)
        at=launch.index(command[0]);launch[at:at]=['--property=AllowedCPUs=46','--property=LimitFSIZE='+str(FILE_LIMIT),
            '--setenv=CUDA_VISIBLE_DEVICES=','--setenv=TMPDIR='+str(temporary),
            '--setenv=OMP_NUM_THREADS=1','--setenv=MKL_NUM_THREADS=1','--setenv=OPENBLAS_NUM_THREADS=1',
            '--setenv=PYTHONDONTWRITEBYTECODE=1']
        require(ops.show(unit).get('ActiveState') not in ('active','activating','deactivating'), 'Fresh owned capability unit')
        owner=None;case=dict(mode=mode,launch=launch,status='UNQUALIFIED')
        launch_began=time.monotonic()
        try:
            returned=ops.run(launch,timeout=10);write(output/'launch-return.json',dict(exit_code=returned.returncode,stdout=returned.stdout,stderr=returned.stderr))
            require(returned.returncode==0, 'CPU capability launch succeeded')
            invocation=helpers['_returned_invocation'](unit,returned.stderr)
            owner=helpers['identity'](ops,unit,[command],invocation=invocation);owner['allowed_cmdlines']=[command]
            write(output/'original-parent-owner.json',owner)
            property_result=ops.run(['systemctl','--user','show',unit,'-p','MemoryMax','-p','MemorySwapMax',
                '-p','CPUQuotaPerSecUSec','-p','KillMode','-p','Restart','-p','AllowedCPUs','-p','LimitFSIZE'],timeout=8)
            properties=dict(line.split('=',1) for line in property_result.stdout.splitlines() if '=' in line)
            require(property_result.returncode==0 and properties.get('MemoryMax')==str(512*2**20)
                and properties.get('MemorySwapMax')=='0' and properties.get('CPUQuotaPerSecUSec')=='1s'
                and properties.get('KillMode')=='control-group' and properties.get('Restart')=='no'
                and properties.get('AllowedCPUs')=='46' and properties.get('LimitFSIZE')==str(FILE_LIMIT),
                'Actual bounded CPU-only service properties')
            write(output/'actual-properties.json',properties)
            started=time.monotonic();app=None
            while time.monotonic()-started<45:
                require(sum(p.stat().st_size for p in output.rglob('*') if p.is_file())<=OBSERVED_ARTIFACT_STOP,'Observed artifact stop threshold')
                current=helpers['identity'](ops,unit,[command],invocation=invocation)
                require(all(current[k]==owner[k] for k in ('main_pid','main_start_ticks','control_group')), 'MainPID/epoch unchanged')
                if app is None and (output/'app-start.json').exists():
                    app=json.loads((output/'app-start.json').read_text())
                    require(app['invocation_id']==invocation and owner['control_group'] in app['cgroup']
                        and app['pid'] in ops.cgroup_pids(owner['control_group'])
                        and app['pid']!=owner['main_pid'] and ops.cmdline(app['pid'])==command[-8:]
                        and ops.start_ticks(app['pid'])==app['start_ticks'], 'Exact native child PID/start/cgroup')
                    write(output/'parent-ready.json',dict(owner=owner,child=app))
                if (output/'app-after-stop.json').exists():
                    observed=json.loads((output/'app-after-stop.json').read_text())
                    require(app and all(observed[k]==app[k] for k in app)
                        and ops.start_ticks(app['pid'])==app['start_ticks']
                        and ops.cmdline(app['pid'])==command[-8:]
                        and app['pid'] in ops.cgroup_pids(owner['control_group']), 'Actual application survived capture boundary')
                    case['live_after_boundary']=dict(owner=current,child=observed)
                    write(output/'parent-survival-verified.json',case['live_after_boundary'])
                    break
                time.sleep(.1)
            require('live_after_boundary' in case, 'Actual bounded post-stop survival witness')
            while time.monotonic()-started<48 and ops.show(unit).get('ActiveState') in ('active','activating','deactivating'):
                time.sleep(.1)
            require(ops.show(unit).get('ActiveState') not in ('active','activating','deactivating')
                    and not ops.cgroup_pids(owner['control_group']), 'Probe cgroup closed')
            require((output/'app-terminal.json').exists(), 'Normal application completion retained')
            rep=output/'trace.nsys-rep';require(rep.is_file() and rep.stat().st_size<=FILE_LIMIT,'Bounded actual report')
            exported=subprocess.run([str(NSYS),'export','--type=sqlite','--force-overwrite=false','--quiet=true',
                '--output='+str(output/'trace.sqlite'),str(rep)],capture_output=True,text=True,timeout=12)
            write(output/'export-result.json',dict(exit_code=exported.returncode,stdout=exported.stdout[-4096:],stderr=exported.stderr[-4096:]))
            require(exported.returncode==0,'Actual bounded export succeeded')
            case.update(status='CPU_NVTX_STOP_AND_APPLICATION_SURVIVAL_PASS',report=report(output/'trace.sqlite',mode))
        except Exception as error:
            case.update(status='FAILED_RETAINED_CPU_CAPABILITY',error=repr(error))
        finally:
            try:
                if owner is not None and ops.show(unit).get('ActiveState') in ('active','activating','deactivating'):
                    current=helpers['identity'](ops,unit,owner['allowed_cmdlines'],invocation=owner['invocation_id'])
                    require(all(current[k]==owner[k] for k in ('main_pid','main_start_ticks','control_group')), 'Exact owned toy cleanup only')
                    ops.terminate_exact_pid(owner['main_pid'],owner['main_start_ticks'])
            except Exception as error:
                case['cleanup_error']=repr(error)
            # An ambiguous launch is never signalled. Retain its allocation until
            # its actual launch-relative50+5s cgroup lifetime has elapsed/closed.
            deadline=max(time.monotonic()+7,launch_began+60)
            while time.monotonic()<deadline:
                closed=ops.show(unit)
                group=closed.get('ControlGroup','') or (owner or {}).get('control_group','')
                empty=not group or not ops.cgroup_pids(group)
                if closed.get('ActiveState') not in ('active','activating','deactivating') and int(closed.get('MainPID','0'))==0 and empty:
                    break
                time.sleep(.1)
            case['closure']=closed
            case['cgroup_empty']=empty
            case['terminal_observed']=closed.get('ActiveState') not in ('active','activating','deactivating') and int(closed.get('MainPID','0'))==0 and empty
            write(output/'case-result.json',case);results.append(case)
        if case['status']!='CPU_NVTX_STOP_AND_APPLICATION_SURVIVAL_PASS':
            break
    result=dict(schema='grpo31_v5_native_trace_CPU_capability_result_v1',cases=results,
        all_cases_pass=len(results)==2 and all(x['status']=='CPU_NVTX_STOP_AND_APPLICATION_SURVIVAL_PASS' and x['terminal_observed'] for x in results),
        scope='CPU-only NVTX capability; no original actor ownership, CUDA tracing, native-model source or training qualification',
        application_CUDA_calls=0,training_episodes=0,original_actor_trace_admitted=False,
        hard_total_artifact_quota_proven=False,artifact_limits='16MiB per file; observed64MiB stop threshold; not a hard total filesystem quota')
    write(root/'result.json',result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',action='store_true');parser.add_argument('--app',choices=['range64','duration30'])
    parser.add_argument('--admission',type=Path);parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if not args.run and not args.app:
        print('{"status":"DEFAULT_OFF","profiler_launches":0,"service_launches":0}');return
    require(args.admission is not None,'Explicit root admission')
    plan=json.loads(args.admission.read_text());require(plan['admission_path']==str(args.admission.resolve()),'Exact runtime path')
    if args.app:
        application(args.app,args.output.resolve(),plan)
    else:
        print(json.dumps(run(plan)))


if __name__=='__main__':main()
