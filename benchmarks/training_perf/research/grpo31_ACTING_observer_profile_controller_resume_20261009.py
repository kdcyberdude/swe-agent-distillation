"""Separate bounded fresh control/wall/ranges jobs; no original episode replay."""
import argparse
import os
from pathlib import Path
import resource
import signal
import socket
import subprocess
import sys
import time
from types import FunctionType
import urllib.request

import grpo31_actor_gpu5_phase_resume_20261008 as original
import grpo31_ACTING_observer_profile_service_resume_20261009 as actor
from grpo31_base_epoch_remaining_binder_seed5_supervisor_v5_resume_20261008 import known_launch_identity

d=actor.d
HERE=Path(__file__).resolve().parent
PREFIX='grpo31-ACTING-observer-profile-'


def routed(function,namespace,changes):
    constants=list(function.__code__.co_consts)
    for old,new in changes:
        if constants.count(old)!=1:raise ValueError('One declared routing constant: '+str(old))
        constants[constants.index(old)]=new
    code=function.__code__.replace(co_consts=tuple(constants))
    if code.replace(co_consts=function.__code__.co_consts)!=function.__code__:
        raise ValueError('Original routing inverse failed')
    result=FunctionType(code,namespace,function.__name__,function.__defaults__,function.__closure__)
    result.__kwdefaults__=function.__kwdefaults__
    return result


def prepared(mode):
    d.require(mode in actor.IDENTITIES,'One fixed fresh profile mode')
    actual=HERE/(PREFIX+mode+'-admitted-plan-v2.json')
    ns=dict(original.__dict__,__file__=str(Path(__file__).resolve()),actor=actor,d=d,
        PREPARATION=HERE/(PREFIX+mode+'-GPU-preparation-v2.json'))
    for name,function in original.__dict__.items():
        if isinstance(function,FunctionType) and function.__globals__ is original.__dict__:
            ns[name]=routed(function,ns,[])
    ns['admit']=routed(original.admit,ns,[('grpo31-actor-gpu5-resume-20261008-admitted-plan-v2.json',actual.name)])
    ns['inherited_queue_lease']=routed(original.inherited_queue_lease,ns,
        [(900,650),('benchmarks/.venv/bin/python','/usr/bin/python3')])
    return ns,actual


def request(manifest_path,output):
    manifest=d.read(manifest_path);mode=manifest['acting_observer_profile_mode']
    ns,actual=prepared(mode);ns['admit'](actual)
    fixture=d.read(HERE/'grpo31-ACTING-observer-profile-first-ACTING-original-operand-v1.json')
    body=d.LAB/'experiments'/manifest['id']/'fixed-ACTING-body.json'
    with body.open('xb') as stream:stream.write(fixture['request_body_utf8'].encode())
    actor.request(manifest_path,output,body_path=body,capacity=False)
    d.require(d.sha(output/'request-body.raw.json')==fixture['request_body_sha256'],'Exact original wire body required')
    response=d.read(output/'response.json')
    baseline=d.json.loads(fixture['baseline_response_body_utf8'])
    d.require(response['prompt_token_ids']==baseline['prompt_token_ids']
        and len(response['choices'])==1 and response['usage']['prompt_tokens']==2626,
        'Same represented original prompt; one actual response')
    d.write(output/'fixed-input-diagnostic-result.json',dict(
        schema='ACTING_original_first_seed2_fixed_input_diagnostic_v1',
        response_id=response['id'],prompt_tokens=2626,output_tokens=response['usage']['completion_tokens'],
        represented_output_tokens_equal=response['choices'][0]['token_ids']==baseline['choices'][0]['token_ids'],
        original_native_terminal_and_CURRENT_witness_readout_still_required=True,
        selected_head_density_qualified=False,performance_qualified=False,optimizer_admission=False,
        K6_admission=False,episode_replay=False))


def execute(output,mode,ns):
    began=time.monotonic();p,_=ns['support']();output.mkdir(mode=0o700)
    lease=ns['inherited_queue_lease'](output)
    template=d.read(HERE/(PREFIX+mode+'-held-service-template-v2.json'))
    d.require(template==actor.build('actor',actor.IDENTITIES[mode],actor.PORTS[mode],False),
        'Fresh exact service template differs')
    manifest=dict(template,root_authorized_once=True)
    out=Path(manifest['resource_request']['artifact_root']);out.mkdir(mode=0o700)
    d.write(out/'manifest.json',manifest)
    runtime=actor.runtime_admission(mode)
    import json
    with (out/'profile-runtime-admission-v1.json').open('xb') as stream:
        stream.write(json.dumps(runtime,sort_keys=True,allow_nan=False).encode()+b'\n')
    d.require(d.sha(out/'profile-runtime-admission-v1.json')==manifest['acting_observer_profile_admission']['sha256'],
        'Exact root-created runtime profile admission')
    d.preflight(out/'manifest.json','actor')
    d.require(not actor.private_tmp(manifest['id']).exists(),'Fresh private TMP required')
    with socket.socket() as sock:sock.bind(('127.0.0.1',actor.PORTS[mode]))
    d.require(p.Ops().show(manifest['unit']).get('ActiveState') not in ('active','activating'),'Target already owned')
    cpus=sorted(os.sched_getaffinity(0));d.require(len(cpus)==9,'Owned queue9 CPU split8+1 required')
    argv=ns['service_argv'](manifest,cpus[:8]);os.sched_setaffinity(0,{cpus[8]})
    d.write(out/'parent_launch_attempt_v2.json',dict(argv=argv,queue_lease=lease,
        service_CPU_affinity=cpus[:8],controller_CPU_affinity=cpus[8:],
        hard_service_lifetime_seconds=600,hard_stop_seconds=20))
    owner=None;error=None;closed=None;result=None;attempted=False
    try:
        attempted=True;launched=subprocess.run(argv,capture_output=True,text=True,timeout=15,check=False)
        d.write(out/'parent_launch_return_v2.json',dict(returncode=launched.returncode,stdout=launched.stdout,stderr=launched.stderr))
        d.require(launched.returncode==0,'Owned systemd launch failed')
        invocation=p._returned_invocation(manifest['unit'],launched.stderr)
        allowed=[manifest['command'][2:],manifest['actor_argv'],
            [str(d.ROOT/'benchmarks/.venv/bin/python'),*manifest['actor_argv']]]
        owner=known_launch_identity(p,manifest['unit'],allowed,invocation=invocation,
            deadline=min(began+100,time.monotonic()+15),audit_path=out/'owner-identity-capture-v1.json')
        owner['allowed_cmdlines']=allowed;d.write(out/'parent_owned_v1.json',owner)
        while time.monotonic()<began+220:
            actor.owned(out/'manifest.json')
            try:
                with urllib.request.urlopen('http://127.0.0.1:'+str(actor.PORTS[mode])+'/health',timeout=2) as response:
                    if response.status==200:break
            except (OSError,urllib.error.URLError):time.sleep(.3)
        else:raise TimeoutError('Original220s setup bound')
        d.write(out/'ready_v2.json',dict(owner=owner,elapsed_seconds=time.monotonic()-began))
        subprocess.run([sys.executable,str(Path(__file__).resolve()),'--run','--request',
            '--manifest',str(out/'manifest.json'),'--output',str(out/'request')],timeout=125,check=True)
        result=d.read(out/'request/fixed-input-diagnostic-result.json')
    except BaseException as exc:error=dict(type=type(exc).__name__,message=str(exc))
    finally:
        if owner is not None:
            try:closed=ns['cleanup'](p,owner,manifest,min(began+630,time.monotonic()+45))
            except BaseException as exc:error=dict(prior_error=error,cleanup_error=repr(exc))
        elif attempted:
            ops=p.Ops();observed=None
            while time.monotonic()<began+630:
                observed=ops.show(manifest['unit']);group=observed.get('ControlGroup','')
                if observed.get('ActiveState') not in ('active','activating','deactivating') and int(observed.get('MainPID','0'))==0 and (not group or not ops.cgroup_pids(group)):break
                time.sleep(.2)
            d.write(out/'unresolved_launch_drain.json',dict(observed=observed,no_unverified_signal=True,
                inherited_queue_lease_retained_through_wait=True,admission=False))
        d.write(output/'result.json',dict(schema='ACTING_observer_fixed_call_phase_v2',mode=mode,
            elapsed_seconds=time.monotonic()-began,service_artifact_root=str(out),queue_lease=lease,
            result=result,error=error,cleanup=closed,original_episode_replay=False,
            density_or_performance_qualified=False,optimizer_admission=False,K6_admission=False))
    d.require(error is None and closed is not None,'Profile diagnostic failed; retain first failure')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true')
    parser.add_argument('--plan',type=Path);parser.add_argument('--output',type=Path)
    parser.add_argument('--request',action='store_true');parser.add_argument('--manifest',type=Path)
    args=parser.parse_args()
    if not args.run:print('DEFAULT_OFF');return
    d.require(os.getpid()>0 and sys.executable=='/usr/bin/python3' and hasattr(os,'pidfd_open'),
        'System interpreter with original exact pidfd cleanup support required')
    resource.setrlimit(resource.RLIMIT_AS,(2**30,2**30))
    if args.request:
        d.require(args.plan is None and args.manifest and args.output,'One exact body request')
        request(args.manifest.resolve(),args.output.resolve());return
    d.require(args.plan and args.output and args.manifest is None,'Root phase plan/output required')
    modes=[m for m in actor.IDENTITIES if args.plan.resolve()==HERE/(PREFIX+m+'-admitted-plan-v2.json')]
    d.require(len(modes)==1,'One exact mode admission path')
    mode=modes[0];ns,_=prepared(mode);ns['admitted_plan']=ns['admit'](args.plan.resolve())
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Original bounded630s phase')))
    signal.alarm(630);execute(args.output.resolve(),mode,ns);signal.alarm(0)


if __name__=='__main__':main()
