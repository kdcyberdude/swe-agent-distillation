"""Default-off leased PP1+PP3 supervisor for one original1800-second episode."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import urllib.request

import grpo31_genuine_service_resume_20261008 as service
d=service.d
HERE=Path(__file__).resolve().parent
PREPARATION=HERE/'grpo31-genuine-episode-resume-20261008-preparation-v1.json'
GLOBAL_DEADLINE=3500
SERVICE_LIFETIME=3300
HARD_STOP=30
PRELAUNCH_MAX=100
LAUNCH_MAX=15


def lifetime_gate(began,now,launches=None):
    if launches is None:
        d.require(now-began<=PRELAUNCH_MAX,'Prelaunch bound exceeded before any systemd child')
        d.require(now+2*LAUNCH_MAX+SERVICE_LIFETIME+HARD_STOP<=began+GLOBAL_DEADLINE,
            'Both unknown launch envelopes must fit held queue lease')
        return None
    d.require(set(launches)=={'acting','summary'} and all(start+SERVICE_LIFETIME>=now+2040+15+120+120+45 for start in launches.values()),
        'BOTH actual services need full1800s attempt+validation+owned-drain margin')
    d.require(now+2040+15+120+120+45<=began+GLOBAL_DEADLINE,'Original attempt plus closure cannot fit controller envelope')
    return dict(attempt_started_monotonic=now,attempt_deadline_monotonic=now+2040,
        service_launch_monotonic=launches,original_episode_seconds=1800,owned_drain_seconds=45,
        launch_client_seconds=15,episode_hard_stop_seconds=120,Docker_cleanup_seconds=120,
        service_remaining_at_admission={key:start+SERVICE_LIFETIME-now for key,start in launches.items()})


def support():
    sys.path.insert(0,str(d.LAB/'orchestration'))
    import qatservicev90_eval_parent_support_v1 as p
    import lease_run
    return p,lease_run


def queue_admission(output,plan_path):
    plan=d.read(plan_path);prepared=d.read(PREPARATION)
    d.require(plan_path==HERE/'grpo31-genuine-episode-resume-20261008-admitted-plan-v2.json'
        and set(plan)-set(prepared)=={'root_source_admission'} and plan['dispatch_admitted'] is True and plan['default_off'] is False,
        'Explicit exact root admission required')
    for key,value in prepared.items():
        if key not in ('source_sha256','dispatch_admitted','default_off'):d.require(plan[key]==value,'Protected phase field changed: '+key)
    d.require(all(plan['source_sha256'].get(name)==digest for name,digest in prepared['source_sha256'].items()),'Prepared source closure omitted')
    review=plan['root_source_admission'];d.require(set(review)=={'path','sha256'} and d.sha(review['path'])==review['sha256'],'Root review binding')
    job=d.read(output.parent/'job.json')
    d.require(job['gpus']==[2,3,4,5] and job['kind']=='diagnostic' and job['diagnostic_timing'] is True
        and job['timeout_seconds']==3600 and job['cpu_threads']==21 and job['max_ram_gib']==144
        and job['environment']=={} and job['max_gpu_memory_mib']=={'2':23000,'3':23000,'4':23000,'5':30000}
        and job['root_authorized_once'] is True and job['dispatch_allowed'] is True
        and job['command']==['/usr/bin/python3',str(Path(__file__).resolve()),'--run','--plan',str(plan_path),'--output','{output}']
        and job['source_sha256']==dict(plan['source_sha256'],**{str(plan_path):d.sha(plan_path)}),'Exact queue resources/command/source closure required')
    for name,digest in job['source_sha256'].items():d.require(d.sha(name)==digest,'Current admitted source changed: '+name)
    inventory=d.read(d.LAB/'inventory/hardware.json')['gpus']
    wanted={str(d.LAB/'orchestration/lease.lock'):fcntl.LOCK_SH,
        **{str(d.LAB/'orchestration/gpu-leases'/f'{inventory[i]["uuid"]}.lock'):fcntl.LOCK_EX for i in (2,3,4,5)}}
    found={}
    for path in Path('/proc/self/fd').iterdir():
        try:target=os.readlink(path)
        except FileNotFoundError:continue
        if target in wanted:
            descriptor=int(path.name);fcntl.flock(descriptor,wanted[target]|fcntl.LOCK_NB);found[target]=descriptor
    d.require(set(found)==set(wanted) and d.read(d.LAB/'orchestration/state.json')['active_lab_jobs']==[],
        'All inherited lease descriptors and empty legacy registry required')
    d.require(callable(getattr(os,'pidfd_open',None)) and callable(getattr(signal,'pidfd_send_signal',None)),
        'Controller interpreter needs callable pidfd functions')
    return plan,dict(job_sha256=d.sha(output.parent/'job.json'),plan_sha256=d.sha(plan_path),inherited_lock_descriptors=found)


def launch_command(manifest,cpus):
    _,lease=support();argv=lease.systemd_command(manifest);index=argv.index(manifest['command'][0])
    argv[index:index]=['--property=AllowedCPUs='+','.join(map(str,cpus)),
        '--setenv=OMP_NUM_THREADS='+str(len(cpus)),'--setenv=MKL_NUM_THREADS='+str(len(cpus)),
        '--setenv=OPENBLAS_NUM_THREADS='+str(len(cpus)),'--setenv=PYTHONDONTWRITEBYTECODE=1']
    return argv


def no_signal_drain(p,manifest,deadline):
    observed=None;closed=False
    while time.monotonic()<deadline:
        observed=p.Ops().show(manifest['unit']);group=observed.get('ControlGroup','')
        closed=observed.get('ActiveState') not in ('active','activating','deactivating') and int(observed.get('MainPID','0'))==0 \
            and (not group or not p.Ops().cgroup_pids(group))
        if closed:break
        time.sleep(.2)
    return dict(observed=observed,terminal_observed=closed,no_unverified_signal=True,
        queue_leases_retained_through_wait=True,admission=False,deadline=deadline)


def cleanup_service(p,owner,manifest,deadline):
    from grpo31_actor_gpu5_phase_resume_20261008 import cleanup
    # The unchanged helper references the prior actor's identical private_tmp.
    return cleanup(p,owner,manifest,deadline)


def runtime_binding(manifests,owners):
    sys.path[:0]=[str(d.ADAPTERS),str(d.LAB/'orchestration')]
    import single5090_native_policy_geometry_v1 as geometry
    binding=dict(schema_version=2,root_authorized_once=True,native_policy_geometry=geometry.GEOMETRY,
        policy=dict(version='base',alias=d.MODEL.name,checkpoint='kaggle:google/gemma-4/other/gemma-4-31b-it-qat-w4a16-ct/2'),
        scope='GENUINE_BASE_DUAL_SCOPE_ONE_ATTEMPT',original_episode_binding_eligible=True)
    for name,manifest in manifests.items():
        out=Path(manifest['resource_request']['artifact_root']);owner=owners[name];workers=[]
        for path in sorted((out/'resident').glob('resident-pp*-*.json')):
            row=d.read(path);process=Path('/proc')/str(row['pid'])
            d.require(row['invocation_id']==owner['invocation_id'] and owner['control_group'] in (process/'cgroup').read_text(),
                'Actual resident worker cgroup/epoch required')
            ticks=int((process/'stat').read_text().rsplit(')',1)[1].split()[19])
            workers.append(dict(pid=row['pid'],pp_rank=row['pp_rank'],start_ticks=ticks,resident_path=str(path),resident_sha256=d.sha(path)))
        binding[name]=dict(artifact_root=str(out),base_url='http://127.0.0.1:'+str(manifest['resource_request']['ports'][0])+'/v1',
            owner_path=str(out/'parent_owned_v1.json'),unit=manifest['unit'],original_service_owner=owner,
            server_config_sha256=d.sha(out/'server_config.json'),native_capture_required=True,workers=workers)
    path=Path(manifests['acting']['resource_request']['artifact_root'])/'current_model_stat_header_witness.json'
    binding['current_checkpoint_full_hash_and_identity']=dict(path=str(path),sha256=d.sha(path))
    d.validate_binding(binding,live=True)
    return binding


def execute(output,plan_path):
    began=time.monotonic();p,_=support();output.mkdir(mode=0o700)
    plan,lease=queue_admission(output,plan_path);cpus=sorted(os.sched_getaffinity(0))
    d.require(len(cpus)==21,'Two8CPUservices,2CPUepisode,2CPU Docker reservation,1CPUcontroller')
    os.sched_setaffinity(0,{cpus[20]})
    manifests={};owners={};launches={};attempted=set();closures={};error=None;episode=None;episode_manifest=None
    def interrupted(signum,frame):raise RuntimeError('Controller interrupted: '+str(signum))
    signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
    try:
        for name,role in (('acting','actor'),('summary','compactor')):
            spec=plan['service_templates'][name];template=d.read(spec['path']);d.require(d.sha(spec['path'])==spec['sha256'],'Template changed')
            expected=service.build(role,template['id'],template['resource_request']['ports'][0],False)
            d.require(template==expected,'Fresh exact service template differs')
            manifest=dict(template,root_authorized_once=True);manifests[name]=manifest
            out=Path(manifest['resource_request']['artifact_root']);out.mkdir(mode=0o700)
            d.write(out/'manifest.json',manifest);d.preflight(out/'manifest.json',role)
            d.write(out/'parent_admission_v1.json',dict(root_authorized_once=True,manifest_sha256=d.sha(out/'manifest.json'),queue_lease=lease,
                diagnostic_only=False,genuine_episode_source_only=True,optimizer_admission=False))
            d.require(not service.private_tmp(manifest['id']).exists(),'Fresh private TMP required')
            with socket.socket() as sock:sock.bind(('127.0.0.1',manifest['resource_request']['ports'][0]))
            d.require(p.Ops().show(manifest['unit']).get('ActiveState') not in ('active','activating'),'Target unit already live')
        lifetime_gate(began,time.monotonic())
        for index,name in enumerate(('acting','summary')):
            manifest=manifests[name];out=Path(manifest['resource_request']['artifact_root'])
            argv=launch_command(manifest,cpus[index*8:(index+1)*8]);attempted.add(name);launches[name]=time.monotonic()
            d.write(out/'parent_launch_attempt.json',dict(argv=argv,service_launch_monotonic=launches[name],service_CPUs=cpus[index*8:(index+1)*8],
                hard_lifetime_seconds=3300,hard_stop_seconds=30,queue_lease=lease))
            launched=subprocess.run(argv,capture_output=True,text=True,timeout=15,check=False)
            d.write(out/'parent_launch_return.json',dict(returncode=launched.returncode,stdout=launched.stdout,stderr=launched.stderr))
            d.require(launched.returncode==0,'Fresh service launch failed')
            invocation=p._returned_invocation(manifest['unit'],launched.stderr)
            allowed=[manifest['command'][2:],manifest['actor_argv'],[str(d.ROOT/'benchmarks/.venv/bin/python'),*manifest['actor_argv']]]
            owner=p.identity(p.Ops(),manifest['unit'],allowed,invocation=invocation);owner['allowed_cmdlines']=allowed
            owners[name]=owner;d.write(out/'parent_owned_v1.json',owner)
        for name,manifest in manifests.items():
            out=Path(manifest['resource_request']['artifact_root'])
            while time.monotonic()<began+900:
                service.owned(out/'manifest.json')
                try:
                    with urllib.request.urlopen('http://127.0.0.1:'+str(manifest['resource_request']['ports'][0])+'/health',timeout=2) as r:
                        if r.status==200:break
                except (OSError,urllib.error.URLError):time.sleep(.3)
            else:raise TimeoutError('Fresh dual-service setup900s exceeded')
        acting=Path(manifests['acting']['resource_request']['artifact_root'])
        command=['/usr/bin/python3',str(Path(__file__).resolve()),'--capacity','--manifest',str(acting/'manifest.json'),'--output',str(acting/'capacity')]
        subprocess.run(command,timeout=50,check=True)
        d.full_prefill_gate(dict(path=str(acting/'capacity/result.json'),sha256=d.sha(acting/'capacity/result.json')),acting/'manifest.json')
        binding=runtime_binding(manifests,owners);d.write(output/'genuine-binding.json',binding)
        from types import SimpleNamespace
        import grpo31_genuine_episode_entry_resume_20261008 as entry
        sys.path[:0]=[str(d.LAB/'orchestration'),str(d.ADAPTERS)]
        import launch_postupdate27_parallel_parent_v1 as original_parent
        args=SimpleNamespace(id=plan['episode_id'],task=plan['task']['instance_id'],seed_base=plan['seeds'][0],iteration=1,
            parallel_attempts=1,episode_seconds=1800,model_receipt=None)
        episode_manifest=entry.build_original(args,binding,d.common_namespace(),original_parent)
        d.require([r['seed'] for r in episode_manifest['episodes']]==plan['seeds'],'Original six seed rows')
        episode_manifest.update(source_sha256={str(Path(n).relative_to(d.ROOT)):v for n,v in plan['source_sha256'].items()},bounded_attempt_index=0)
        episode_out=Path(episode_manifest['resource_request']['artifact_root']);episode_out.mkdir(mode=0o700);(episode_out/'group').mkdir(mode=0o700)
        d.write(episode_out/'manifest.json',episode_manifest)
        lifetime=lifetime_gate(began,time.monotonic(),launches);d.write(episode_out/'attempt-lifetime-admission.json',lifetime)
        # Episode is independently capped outside this controller; no original attempt timeout is shortened.
        episode_service=dict(id=plan['episode_id'],unit=episode_manifest['unit'],command=['/usr/bin/env','CUDA_VISIBLE_DEVICES=',
            'GRPO_LAB_GROUNDED_K6_MANIFEST='+str(episode_out/'manifest.json'),
            'PYTHONPATH='+str(HERE)+':'+str(d.ADAPTERS)+':'+str(d.ROOT/'benchmarks'),
            str(d.ROOT/'benchmarks/.venv/bin/python'),str(entry.__file__),'--run','--manifest',str(episode_out/'manifest.json'),'--index','0'],
            resource_request=dict(artifact_root=str(episode_out),cpu_threads=2,host_ram_peak_gib_estimate=4,host_ram_reserve_gib=0,
                timeout_seconds=2040,timeout_stop_seconds=120))
        episode_argv=launch_command(episode_service,cpus[16:18])
        d.write(episode_out/'parent_episode_effective_bounds_v1.json',dict(process_MemoryMax_bytes=4*2**30,
            Docker_memory_limit_bytes=8*2**30,Docker_slots=1,aggregate_RAM_reservation_GiB=144,
            scope='Prospective launch limits; actual episode child independently verifies systemd properties before original run_attempt'))
        episode=dict(manifest=episode_service,owner=None,out=episode_out,launch_monotonic=time.monotonic())
        launched=subprocess.run(episode_argv,capture_output=True,text=True,timeout=15,check=False)
        d.write(episode_out/'parent_launch_return.json',dict(returncode=launched.returncode,stdout=launched.stdout,stderr=launched.stderr,argv=episode_argv))
        d.require(launched.returncode==0,'Owned episode controller launch failed')
        invocation=p._returned_invocation(episode_manifest['unit'],launched.stderr)
        allowed=[episode_service['command'][1:],episode_service['command'][4:]]
        owner=p.identity(p.Ops(),episode_manifest['unit'],allowed,invocation=invocation);owner['allowed_cmdlines']=allowed
        episode['owner']=owner
        d.write(episode_out/'parent_owned_v1.json',owner)
        while time.monotonic()<lifetime['attempt_deadline_monotonic']+120:
            props=p.Ops().show(owner['unit'])
            if props.get('ActiveState') not in ('active','activating','deactivating') and int(props.get('MainPID','0'))==0:break
            time.sleep(.5)
        d.write(episode_out/'actual-terminal-owned.json',p.terminal_owned(p.Ops(),owner))
        result=d.read(episode_out/'bounded-episode-result.json')
        d.require(result['result']['status']=='complete','Original episode did not complete; retain failure')
    except BaseException as exc:error=dict(type=type(exc).__name__,message=str(exc))
    finally:
        # Every launched child has a known launch-relative hard envelope. Failed cleanup never releases leases early.
        if episode is not None:
            try:
                d.require(episode['owner'] is not None,'Unknown episode launch is never signalled')
                now=p.identity(p.Ops(),episode['owner']['unit'],episode['owner']['allowed_cmdlines'],invocation=episode['owner']['invocation_id'])
                d.require(now['main_pid']==episode['owner']['main_pid'] and now['main_start_ticks']==episode['owner']['main_start_ticks'],'Episode cleanup epoch changed')
                p.Ops().terminate_exact_pid(now['main_pid'],now['main_start_ticks'])
            except BaseException:pass
            closures['episode']=no_signal_drain(p,episode['manifest'],min(began+3500,episode['launch_monotonic']+15+2040+120))
            try:
                d.require(closures['episode']['terminal_observed'],'Episode process must be terminal before owned Docker cleanup')
                sys.path.insert(0,str(d.ADAPTERS))
                from real5_cleanup_v1 import AttemptDockerCleanup
                closures['Docker']=AttemptDockerCleanup(max_seconds=120)(episode_manifest['episodes'][0]['output_directory'])
                d.require(closures['Docker']['reconciled'] is True,'Original workspace-owned Docker cleanup failed')
            except BaseException as exc:
                closures['Docker']=dict(reconciled=False,error=repr(exc));error=dict(prior_error=error,Docker_cleanup_failure=repr(exc))
        for name in reversed(tuple(attempted)):
            manifest=manifests[name]
            try:
                d.require(name in owners,'Unidentified launch requires no-signal drain')
                closures[name]=cleanup_service(p,owners[name],manifest,min(began+3500,time.monotonic()+45))
            except BaseException as exc:
                closures[name]=dict(cleanup_failure=repr(exc),drain=no_signal_drain(p,manifest,min(began+3500,launches[name]+15+3330)))
                error=dict(prior_error=error,cleanup_failure=name)
        d.write(output/'result.json',dict(schema='grpo31_genuine_one_episode_phase_v1',completed=error is None,error=error,
            wall_seconds=time.monotonic()-began,queue_lease=lease,service_manifests=manifests,service_owners=owners,
            service_launch_monotonic=launches,closures=closures,episode_directory=str(episode['out']) if episode else None,
            original_episode_seconds=1800,planned_group_denominator=6,optimizer_admission=False,K6_admission=False,
            full_cycle_admission=False,quality_admission=False,performance_qualified=False))
    d.require(error is None and time.monotonic()-began<=3500,'Bounded genuine phase failed; retained failure cannot qualify full cycle')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true');parser.add_argument('--plan',type=Path)
    parser.add_argument('--output',type=Path);parser.add_argument('--capacity',action='store_true');parser.add_argument('--manifest',type=Path);args=parser.parse_args()
    if args.capacity:service.request(args.manifest.resolve(),args.output.resolve(),capacity=True)
    elif args.run:execute(args.output.resolve(),args.plan.resolve())
    else:print('{"status":"DEFAULT_OFF","GPU_calls":0,"service_launches":0,"episode_attempts":0}')
