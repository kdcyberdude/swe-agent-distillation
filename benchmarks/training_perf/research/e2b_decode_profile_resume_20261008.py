"""Default-off original observer one-arm decode profile; no real episode."""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import time
import urllib.error
from urllib.request import Request,urlopen
import uuid

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
UUID='GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4'
ARMS=['original']
BUDGET={'CPU_threads':5,'actor_threads':4,'parent_threads':1,'RAM_GiB':50,
    'GPU_added_MiB':30000,'worker_seconds':230,'external_seconds':240,
    'actor_ready_seconds':75,'request_timeout_seconds':60,'cleanup_reserve_seconds':10}


def require(ok,reason):
    if not ok:raise ValueError(reason)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for data in iter(lambda:f.read(1<<20),b''):h.update(data)
    return h.hexdigest()


def read(path):return json.loads(Path(path).read_text())


def pin(value):
    require(sha(value['path'])==value['sha256'],'Source/evidence pin changed')
    return read(value['path'])


def write(path,value):
    with Path(path).open('x') as f:json.dump(value,f,indent=2,allow_nan=False);f.write('\n')


PROFILER_CONFIG={'profiler':'torch','ignore_frontend':True,'delay_iterations':8,'max_iterations':16,
    'torch_profiler_with_stack':False,'torch_profiler_with_flops':False,'torch_profiler_with_memory':False,
    'torch_profiler_use_gzip':False,'torch_profiler_dump_cuda_time_total':False,'torch_profiler_record_shapes':True}


def profile_config(output):
    return {**PROFILER_CONFIG,'torch_profiler_dir':str(output/'torch-profile')}


def trace_inventory(output,worker_pid):
    directory=output/'torch-profile'
    require(directory.is_dir() and not any(p.is_symlink() for p in directory.rglob('*')),'Fresh nonsymlink profiler traces required')
    files=sorted(p for p in directory.rglob('*') if p.is_file())
    require(len(files)==1 and files[0].name.endswith('.pt.trace.json') and 0<files[0].stat().st_size<=64*2**20,
        'Exactly one bounded raw worker trace required')
    path=files[0];trace=read(path);devices=trace.get('deviceProperties',[])
    require(len(devices)==1 and devices[0]['computeMajor']==12 and devices[0]['computeMinor']==0,
        'One SM120 profiler device required')
    events=trace['traceEvents'];kernels=[e for e in events if e.get('cat')=='kernel']
    require(kernels and {e.get('args',{}).get('device') for e in kernels}=={0}
        and len({e['pid'] for e in kernels})==1,'Exactly one visible CUDA device/PID required')
    cpu_pids={e['pid'] for e in events if e.get('cat')=='cpu_op'}
    require(cpu_pids=={worker_pid},'Raw CPU profile must bind actual actor worker PID')
    return {'path':str(path),'sha256':sha(path),'bytes':path.stat().st_size,'deviceProperties':devices,
        'actual_worker_PID':worker_pid,'CUDA_event_PID':kernels[0]['pid'],'visible_CUDA_devices':[0],
        'kernel_count':len(kernels),'CPU_event_PIDs':sorted(cpu_pids),'InputDims_assessed_for_M1':False}


def actor_command(packet,output):
    argv=[str(ROOT/'benchmarks/.venv/bin/python'),str(HERE/'e2b_actor_chat_entry_v1.py'),
        *packet['actor']['argv'][1:],*packet['actor_overrides'],'--lora-modules',
        packet['identity']['actor_alias']+'='+packet['initial_adapter']['directory']]
    require(argv.count('--worker-extension-cls')==1,'Unique original observer route required')
    i=argv.index('--worker-extension-cls')+1
    require(argv[i]=='e2b_reboot_committed_sampler_resume_20261008.CommittedCycleWitness','Original observer route changed')
    argv[i]='e2b_batched_sampler_observer_resume_20261008.ObserverScreenWitness'
    require('--profiler-config' not in argv,'Original actor already has profiler override')
    return argv+['--profiler-config',json.dumps(profile_config(output),separators=(',',':'))]


def preflight(plan):
    require(plan['schema']=='e2b_decode_profile_plan_v1' and plan['dispatch_admitted'] is True
        and plan['default_off'] is False,'Explicit root admission required')
    require(plan['budget']==BUDGET and plan['arms']==ARMS and plan['gpus']==[0]
        and os.environ.get('CUDA_VISIBLE_DEVICES')==UUID and len(os.sched_getaffinity(0))==5,
        'Exact GPU0/5CPU/budget/arm route required')
    for path,digest in plan['source_sha256'].items():require(sha(path)==digest,'Pinned source changed: '+path)
    require(plan['profiler_config']==PROFILER_CONFIG,'Exact bounded installed profiler config required')
    earned=pin(plan['earned_observer_readout'])
    require(earned['status']=='THREE_ARM_ACTUAL_OBSERVER_CHECKS_ADMITTED' and all(earned[n] is True for n in
        ('committed_token_ids_exact_across_arms','committed_q_exact_across_arms','represented_raw_vocab_rows_exact_across_arms'))
        and earned['performance_qualified'] is earned['whole_cycle_qualified'] is earned['quality_qualified'] is False,
        'Earned original observer scope/qualification differs')
    packet=pin(plan['original_eight_request_packet']);basis=pin(plan['actual_eight_request_readout'])
    require(basis['status']=='partial_cycle_retained' and basis['error']=='ValueError: collector0 child deadline exceeded'
        and packet['episode_timeout_seconds']==120 and packet['rollout_budget']['max_steps']==8,
        'Retained unchanged8step/120s failure basis differs')
    require(packet['graphics_session']==plan['graphics_session']
        and packet['identity']['adapter_sha256']==sha(packet['initial_adapter']['path']),
        'Original current graphics or nonzero adapter identity differs')
    checkpoint=packet['checkpoint_identity'];path=Path(checkpoint['path']);stat=path.stat()
    require([stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns]==checkpoint['stat'],'Frozen checkpoint identity changed')
    with path.open('rb') as f:
        n=int.from_bytes(f.read(8),'little');require(0<n<=16*2**20 and hashlib.sha256(f.read(n)).hexdigest()==checkpoint['header_sha256'],
            'Frozen checkpoint header differs')
    retained=pin(plan['retained_HTTP_request']);body=json.loads(retained['request_utf8'])
    require(body['model']==packet['identity']['actor_alias'] and body['seed']==packet['seeds'][0]
        and body['max_tokens']==512 and body['temperature']==body['top_p']==1 and body['top_k']==0
        and not body.get('stream',False),'Original prompt/512token/seed/neutral body differs')
    return packet,body


def run(plan,plan_path,output):
    began=time.monotonic();packet,body=preflight(plan)
    from e2b_actor_density_v1 import inherited_leases,child_caps,tree,stop_owned,clean_env,LAB,UUIDS,sample
    from e2b_owner_snapshot_v2 import check_owners,process_identity
    from e2b_cycle_runtime_witness_v1 import check_realized
    from e2b_chat_capture_v1 import parse_chat
    from e2b_batched_sampler_observer_resume_20261008 import validate_committed
    require(process_identity(plan['graphics_session']['pid'])=={k:plan['graphics_session'][k]
        for k in ('pid','start_ticks','UID','boot_id','argv_sha256','cwd','exe')},'Live exact graphics epoch differs')
    leases=inherited_leases((0,));allocation=sorted(os.sched_getaffinity(0));actor_cores=allocation[:4];parent_cores=allocation[4:]
    require(ctypes.CDLL(None).prctl(36,1,0,0,0)==0,'Subreaper setup failed');parent=os.getpid()
    os.sched_setaffinity(0,parent_cores)
    require(not output.exists(),'Fresh output directory required');output.mkdir(parents=True)
    write(output/'executed-plan.json',plan)
    record={'schema':'e2b_decode_profile_runtime_v1','status':'starting','plan_sha256':sha(plan_path),
        'entry_sha256':sha(__file__),'physical_GPU':0,'UUID':UUID,'allocated_cores':allocation,
        'actor_cores':actor_cores,'parent_cores':parent_cores,'budget':BUDGET,'arms':[],'inherited_leases':leases,
        'lease_FD_paths':{str(fd):os.readlink('/proc/self/fd/'+str(fd)) for fd in leases},
        'boot_id':Path('/proc/sys/kernel/random/boot_id').read_text().strip(),'sampling_arithmetic_changed':False,
        'learner_launched':False,'real_episode_or_grader_launched':False,'optimizer_updates':0,
        'performance_qualified':False,'whole_cycle_qualified':False,'quality_qualified':False,'automatic_promotion':False}
    baseline=sample(LAB);record['baseline_snapshot']=baseline;process=None
    record['peak_resources']={'aggregate_RSS_bytes':0,'GPU0_added_MiB':0}
    require(all(o['type']=='G' for o in baseline['gpus'][0]['owners']),
        'Unleased foreign baseline GPU0 owner')
    def gate():
        require(time.monotonic()-began<220,'Actor-only work deadline leaves cleanup reserve')
        snapshot,processes=check_owners(parent,[0],baseline,output,graphics_exception=plan['graphics_session'])
        rss=sum(r['rss'] for r in processes.values());added=snapshot['gpus'][0]['memory_mib']-baseline['gpus'][0]['memory_mib']
        record['peak_resources']['aggregate_RSS_bytes']=max(record['peak_resources']['aggregate_RSS_bytes'],rss)
        record['peak_resources']['GPU0_added_MiB']=max(record['peak_resources']['GPU0_added_MiB'],added)
        require(rss<=50*2**30 and added<=30000,'Actor-only RAM/GPU cap exceeded')
        for pid in processes:
            for tid in (Path('/proc')/str(pid)/'task').glob('*'):
                try:require(os.sched_getaffinity(int(tid.name)).issubset(parent_cores if pid==parent else actor_cores),
                    'Owned thread escaped actor-only CPU partition')
                except ProcessLookupError:pass
        return snapshot
    def http(path,data=None,timeout=5):
        gate();raw=None if data is None else json.dumps(data,separators=(',',':')).encode()
        req=Request(packet['actor']['endpoint'].removesuffix('/v1')+path,data=raw,
            headers={'Content-Type':'application/json'},method='POST' if data is not None else 'GET')
        with urlopen(req,timeout=timeout) as response:text=response.read().decode();code=response.status
        gate();return json.loads(text),text,code
    def rpc(method,args,path):
        value,raw,status=http('/collective_rpc',{'method':method,'args':args,'kwargs':{},'timeout':30},35)
        write(path,{'method':method,'args':args,'response_utf8':raw,'HTTP_status':status})
        require(status==200 and len(value['results'])==1,'Actual TP1 RPC result required');return value['results'][0]
    def terminate(*_):raise TimeoutError('Actor-only termination/hard wall')
    signal.signal(signal.SIGTERM,terminate);signal.signal(signal.SIGALRM,terminate)
    remaining=began+230-time.monotonic()
    require(0<remaining<=230,'Preflight consumed the absolute230s lifetime')
    signal.setitimer(signal.ITIMER_REAL,remaining)
    try:
        gate();argv=actor_command(packet,output)
        record['profiler_config']=profile_config(output)
        record['profiler_scope']='Installed worker profiler only, delay8/max16, same original observer/request/native arithmetic; no M1 assumption.'
        environment={**clean_env(),**packet['actor']['environment'],**packet['actor_extra_environment'],
            'CUDA_VISIBLE_DEVICES':UUID,'E2B_ACTOR_TERMINAL_DIR':str(output/'engine-terminals'),
            'PYTHONDONTWRITEBYTECODE':'1'}
        with (output/'actor.log').open('x') as log:
            process=subprocess.Popen(argv,env=environment,stdout=log,stderr=subprocess.STDOUT,pass_fds=leases,
                start_new_session=True,preexec_fn=lambda:child_caps(actor_cores,parent))
            record['actor_PID']=process.pid;record['actor_start_identity']=process_identity(process.pid);record['actor_argv']=argv
            ready=time.monotonic()+75
            while True:
                require(process.poll() is None and time.monotonic()<ready,'Actor ready deadline/exit')
                try:models,raw,status=http('/v1/models')
                except (urllib.error.URLError,TimeoutError):time.sleep(.25);continue
                require(status==200 and packet['identity']['actor_alias'] in {m['id'] for m in models['data']},'Bound actor alias absent')
                break
            record['startup_seconds']=time.monotonic()-began;write(output/'models.json',models)
            runtime=rpc('e2b_cycle_runtime_witness_v1',[],output/'realized-head.json');check_realized(runtime)
            require(runtime['CUDA_VISIBLE_DEVICES']==UUID,'Realized actor on wrong GPU')
            # Public adapter registration is lazy. One declared, unobserved
            # single-token activation request precedes the resident-byte RPC.
            activation={**body,'request_id':'e2b-'+uuid.uuid4().hex,'max_tokens':1}
            activated,activation_raw,status=http('/v1/chat/completions',activation,60)
            write(output/'activation.json',{'request':activation,'response_utf8':activation_raw,'HTTP_status':status,
                'scope':'One-token adapter activation only; no observed action-density or rollout claim'})
            require(status==200 and activated['model']==body['model'],'Bound adapter activation failed')
            resident=rpc('e2b_resident_adapter_witness',[packet['initial_adapter']['directory'],
                packet['identity']['adapter_sha256'],packet['identity']['adapter_id']],output/'resident-adapter.json')
            require(resident['actual_adapter_bytes_loaded'] is True and resident['actual_nonzero_B_bytes_loaded'] is True,
                'Original nonzero resident adapter not verified')
            token_body={k:body[k] for k in ('model','messages','tools','chat_template_kwargs') if k in body}
            tokenized,raw,status=http('/tokenize',token_body,30)
            write(output/'tokenize.json',{'request':token_body,'response_utf8':raw,'HTTP_status':status})
            expected=pin(plan['retained_tokenize']);old=json.loads(expected['response_utf8'])
            require(status==200 and tokenized['tokens']==old['tokens'] and tokenized['count']==len(old['tokens']),
                'Original represented prompt IDs differ')
            prompt=tokenized['tokens'];prompt_sha=hashlib.sha256(json.dumps(prompt,separators=(',',':')).encode()).hexdigest()
            for arm in ARMS:
                # The installed public endpoint requires quiet requests, and reports false
                # when blocks remain held. A false reset never becomes a timing comparison.
                reset,reset_raw,status=http('/reset_prefix_cache',{},10)
                write(output/(arm+'.prefix-reset.json'),{'HTTP_status':status,'response_utf8':reset_raw})
                require(status==200 and reset.get('success') is True,'Public quiet prefix reset failed')
                request={**body,'request_id':'e2b-'+uuid.uuid4().hex};external='chatcmpl-'+request['request_id']
                armed=rpc('e2b_begin_distribution_witness',[external,prompt_sha,body['model'],
                    packet['initial_adapter']['directory'],512,arm],output/(arm+'.arm.json'))
                require(armed['armed'] is True and armed['worker_pid']==runtime['worker_pid'] and armed['observer_arm']==arm,
                    'Current actual observer arm/worker mismatch')
                rpc('profile',[True,'E2B_SMALL_GRPO_DECODE'],output/'profile-start.json')
                request_began=time.monotonic();response,http_raw,status=http('/v1/chat/completions',request,60)
                elapsed=time.monotonic()-request_began
                rpc('profile',[False],output/'profile-stop.json')
                record['trace_inventory']=trace_inventory(output,runtime['worker_pid'])
                write(output/(arm+'.http.json'),{'request_utf8':json.dumps(request,separators=(',',':')),
                    'response_utf8':http_raw,'HTTP_status':status,'request_wall_seconds':elapsed})
                witness=rpc('e2b_take_distribution_witness',[external],output/(arm+'.sampler.json'))
                validate_committed(witness)
                terminal_path=output/'engine-terminals'/(response['id']+'.json');terminal=read(terminal_path)
                require(terminal['API_server_pid']==process.pid and terminal['observer_source_sha256']==
                    plan['source_sha256'][str(HERE/'e2b_actor_chat_entry_v1.py')],'Actual API terminal/source differs')
                actual_prompt,ids,scores=parse_chat(request,response,terminal)
                require(status==200 and actual_prompt==prompt and len(witness['steps'])==len(ids)
                    and [s['sampled_token_id'] for s in witness['steps']]==ids
                    and [s['sampling_logprob'] for s in witness['steps']]==scores,'Actual full committed HTTP/token/q alignment differs')
                record['arms'].append({'arm':arm,'request_wall_seconds':elapsed,'completion_tokens':len(ids),
                    'raw_q':scores,'token_ids':ids,'discarded_prefill_calls':len(witness['discarded_prefill_steps']),
                    'sampler_path':str(output/(arm+'.sampler.json')),'sampler_sha256':sha(output/(arm+'.sampler.json')),
                    'terminal_path':str(terminal_path),'terminal_sha256':sha(terminal_path),
                    'sampler_host_work_wall_seconds':sum(s.get('observer_host_work',{}).get('callback_wall_seconds',0.)
                        for s in witness['steps']+witness['discarded_prefill_steps']) if arm=='batched' else None})
            record['status']='ONE_ARM_DECODE_PROFILE_REPLAY_RETAINED'
            record['single_original_arm_complete']=all(a['token_ids']==record['arms'][0]['token_ids']
                and a['raw_q']==record['arms'][0]['raw_q'] for a in record['arms'])
    except Exception as error:
        record.update(status='FAILURE_RETAINED',error=type(error).__name__+': '+str(error))
    finally:
        signal.signal(signal.SIGTERM,signal.SIG_IGN);signal.alarm(0)
        record['stopped_owned_processes']=stop_owned((process,));record['final_snapshot']=sample(LAB)
        record['worker_wall_seconds']=time.monotonic()-began
        record['peak_parent_RSS_bytes']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
        record['scope']='One original observer firstchat decode profile, same real prompt/seed/512 cap and nonzero actor adapter. Installed profiler overhead/sharedhost diagnostic only; no task, reward, K6, learner, cycle, quality or speed claim.'
        write(output/'observer-actor-screen.json',record)
    print(json.dumps({'status':record['status'],'seconds':record['worker_wall_seconds']}))
    return 0 if record['status']=='ONE_ARM_DECODE_PROFILE_REPLAY_RETAINED' else 1


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true')
    parser.add_argument('--plan',type=Path);parser.add_argument('--output',type=Path);args=parser.parse_args()
    if not args.run:
        print(json.dumps({'dispatch_admitted':False,'GPU_calls':0,'HTTP_calls':0,'framework_imports':0}));return
    require(args.plan and args.output,'Declare admitted plan/output')
    raise SystemExit(run(read(args.plan),args.plan,args.output))


if __name__=='__main__':main()
