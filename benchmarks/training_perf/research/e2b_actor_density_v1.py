"""Bounded local E2B actor/native density diagnostic; parent queue owns leases.

HTTP raw density correspondence only. No training, reward, real tool episode,
resident adapter byte proof or effective sampler tap is claimed.
"""
import argparse
import ctypes
import fcntl
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(HERE.parent))
from gpu_queue import LAB,UUIDS,sample


def require(ok,message):
    if not ok:raise ValueError(message)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for piece in iter(lambda:stream.read(2**20),b''):h.update(piece)
    return h.hexdigest()


def write(path,value):
    with Path(path).open('x') as stream:json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')


def load_module(path,name):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def packet_gate(packet):
    require(packet['gpus']==[0,2] and packet['server_cores']==list(range(8)) and packet['learner_cores']==list(range(8,12)),
            'Exact disjoint actorGPU0/nativeGPU2/core assignment required')
    for path,digest in packet['source_sha256'].items():require(sha(path)==digest,'Pinned diagnostic source/input changed: '+path)
    checkpoint=packet['actor']['checkpoint_identity'];path=Path(checkpoint['path']);stat=path.stat()
    require([stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns]==checkpoint['stat'],'Frozen base checkpoint stat changed')
    with path.open('rb') as stream:size=int.from_bytes(stream.read(8),'little');require(hashlib.sha256(stream.read(size)).hexdigest()==checkpoint['header_sha256'],'Frozen base checkpoint header changed')
    require(packet['thresholds']=={'mean_abs_logprob_error':.02,'max_abs_logprob_error':.10},'Predeclared density pilot gates changed')


def request_body(case,alias,*,echo=False,sampled=None):
    prompt=case['input_ids'] if not echo else case['input_ids']+sampled
    require(0<len(prompt)<=32735,'Represented diagnostic prompt ceiling violated')
    return {'model':alias,'prompt':prompt,'max_tokens':1 if echo else 32,'echo':echo,
        'logprobs':0,'prompt_logprobs':0 if echo else None,'temperature':1.,'top_p':1.,'top_k':0,'min_p':0.,
        'presence_penalty':0.,'frequency_penalty':0.,'repetition_penalty':1.,'n':1,'stream':False,
        'stop':[],'stop_token_ids':[],'ignore_eos':False,'min_tokens':0,'truncate_prompt_tokens':None,
        'add_special_tokens':False,'return_token_ids':True,'return_tokens_as_token_ids':True,
        'skip_special_tokens':False,'seed':case['seed']}


def parse_response(body,response):
    require(response.get('model')==body['model'] and isinstance(response.get('id'),str) and len(response.get('choices',[]))==1,'Response identity/alias/choice count differs')
    choice=response['choices'][0];tokens=choice.get('token_ids');prompt=body['prompt'];usage=response.get('usage',{})
    require(choice.get('index')==0 and choice.get('prompt_token_ids')==prompt and isinstance(tokens,list) and tokens and
        all(type(t) is int and t>=0 for t in tokens) and choice.get('finish_reason') in ('stop','length'),
        'Missing complete terminal token IDs or prompt substitution')
    require(len(tokens)<=body['max_tokens'] and usage.get('prompt_tokens')==len(prompt) and usage.get('completion_tokens')==len(tokens) and usage.get('total_tokens')==len(prompt)+len(tokens),'HTTP token counts differ')
    logs=choice.get('logprobs') or {};ids=prompt+tokens if body['echo'] else tokens
    values=logs.get('token_logprobs');require(logs.get('tokens')==[f'token_id:{t}' for t in ids] and isinstance(values,list) and len(values)==len(ids),'Raw score/token alignment differs')
    real=values[1:] if body['echo'] else values
    require((not body['echo'] or values[0] is None) and all(type(v) in (int,float) and math.isfinite(v) and v<=0 for v in real),'Nonfinite raw logprob or echo shift differs')
    if body['echo']:
        prompt_logs=choice.get('prompt_logprobs');require(isinstance(prompt_logs,list) and len(prompt_logs)==len(prompt) and prompt_logs[0] is None,'Independent prompt logprobs absent')
        for position in range(1,len(prompt)):
            score=(prompt_logs[position].get(str(prompt[position])) or {}).get('logprob')
            require(type(score) in (int,float) and math.isfinite(score) and math.isclose(score,values[position],abs_tol=1e-6,rel_tol=0),'Echo/prompt raw logprob mismatch')
    return {'generated_token_ids':tokens,'raw_generated_logprobs':values[len(prompt):] if body['echo'] else values,
        'raw_prompt_logprobs':values[:len(prompt)] if body['echo'] else None,'finish_reason':choice['finish_reason'],
        'stop_reason':choice.get('stop_reason'),'response_id':response['id'],'terminal_token_id':tokens[-1]}


def comparisons(actor,native):
    require(len(actor)==len(native) and actor,'Every original selected action required')
    require(all(math.isfinite(v) and v<=0 for v in actor+native),'Nonfinite or positive density')
    errors=[abs(a-b) for a,b in zip(actor,native)];ordered=sorted(errors)
    return {'actions':len(errors),'mean_abs_logprob_error':math.fsum(errors)/len(errors),'max_abs_logprob_error':max(errors),
        'median_abs_error':ordered[len(ordered)//2],'p95_abs_error':ordered[min(len(ordered)-1,math.ceil(.95*len(ordered))-1)],
        'passed':math.fsum(errors)/len(errors)<=.02 and max(errors)<=.10,
        'per_action_absolute_errors':errors,'actor_raw_logprobs':actor,'native_teacher_forced_logprobs':native}


def inherited_leases(indices):
    wanted={str(LAB/'lease.lock'):'READ',**{str(LAB/'gpu-leases'/f'{UUIDS[i]}.lock'):'WRITE' for i in indices}}
    found={}
    for entry in Path('/proc/self/fd').iterdir():
        try:
            path=os.readlink(entry)
            if path in wanted and any('FLOCK' in line and wanted[path] in line.split() for line in Path('/proc/self/fdinfo/'+entry.name).read_text().splitlines() if line.startswith('lock:')):found[path]=int(entry.name)
        except FileNotFoundError:pass
    require(set(found)==set(wanted),'Inherited LAB shared/UUID exclusive OFD lease descriptors required')
    for path in wanted:
        with Path(path).open('a') as probe:
            try:fcntl.flock(probe,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:continue
            raise ValueError('Inherited descriptor does not exclude conflicting lease')
    return tuple(found.values())


def child_caps(cores,parent):
    require(ctypes.CDLL(None).prctl(1,signal.SIGTERM,0,0,0)==0 and os.getppid()==parent,'Parent-death signal setup failed')
    os.sched_setaffinity(0,cores)


def tree(ancestor):
    rows={}
    for file in Path('/proc').glob('[0-9]*/stat'):
        try:
            fields=file.read_text().rsplit(')',1)[1].split();rows[int(file.parent.name)]={'ppid':int(fields[1]),'pgid':int(fields[2]),'ticks':int(fields[19]),'rss':int(fields[21])*os.sysconf('SC_PAGE_SIZE')}
        except (FileNotFoundError,ProcessLookupError):pass
    selected={ancestor}
    while True:
        more={pid for pid,row in rows.items() if row['ppid'] in selected}-selected
        if not more:break
        selected|=more
    return {pid:rows[pid] for pid in selected if pid in rows}


def stop_owned(processes):
    # This subreaper owns only the explicitly started actor and learner children.
    # Include adopted grandchildren after a parent exits, and recheck PID start times.
    identities={}
    for sig in (signal.SIGTERM,signal.SIGKILL):
        identities.update({pid:row for pid,row in tree(os.getpid()).items() if pid!=os.getpid()})
        for pid,row in identities.items():
            try:
                fields=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
                if int(fields[19])==row['ticks']:os.kill(pid,sig)
            except (FileNotFoundError,ProcessLookupError):pass
        if sig==signal.SIGTERM:
            time.sleep(.2)
    for process in processes:
        if process is not None:process.wait(timeout=2)
    while True:
        try:
            if os.waitpid(-1,os.WNOHANG)[0]==0:break
        except ChildProcessError:break
    return [{'pid':pid,'start_ticks':row['ticks'],'pgid':row['pgid']} for pid,row in identities.items()]


def clean_env():
    return {k:v for k,v in os.environ.items() if not k.endswith(('_API_KEY','_ACCESS_TOKEN')) and k not in ('HF_TOKEN','HUGGINGFACE_HUB_TOKEN','OPENAI_API_KEY','ANTHROPIC_API_KEY')}


def learner(packet,input_path,output):
    import torch
    from safetensors.torch import load_file
    require(os.environ['CUDA_VISIBLE_DEVICES']==UUIDS[2] and torch.cuda.device_count()==1,'Learner must expose physicalGPU2 only')
    torch.set_num_threads(4);torch.cuda.set_device(0)
    native=load_module(HERE/'e2b_grpo_native_v1.py','_actual_e2b_density_native')
    policy=native.make_policy(device='cuda:0');policy.eval();cases=json.loads(Path(input_path).read_text())
    base_params={name:p for name,p in policy.named_parameters() if p.requires_grad}
    rows=[]
    for mode in ('base','adapter') if packet.get('adapter') else ('base',):
        if mode=='adapter':
            weights=load_file(packet['adapter']['source_full_adapters'],device='cpu')
            weights={name.removeprefix('module.'):value for name,value in weights.items()}
            require(set(weights)==set(base_params),'Retained SFT/native adapter topology differs')
            with torch.no_grad():
                for name,parameter in base_params.items():parameter.copy_(weights[name])
        for item in cases:
            if item['mode']!=mode:continue
            segment=native.objective.Segment.from_dict(item['segment'])
            with torch.no_grad():scores=native.score_selected_actions(policy,segment).float().cpu().tolist()
            generated=comparisons(item['actor_generated_logprobs'],scores)
            prompt=comparisons(item['actor_prompt_logprobs'],scores)
            rows.append({'mode':mode,'case':item['case'],'input_ids':list(segment.input_ids),'action_mask':list(segment.action_mask),
                'positions':[i for i,v in enumerate(segment.action_mask) if v],'actor_generated_vs_native':generated,
                'actor_prompt_vs_native':prompt,'passed':generated['passed'] and prompt['passed']})
            if not rows[-1]['passed']:break
        if rows and not rows[-1]['passed']:break
    torch.cuda.synchronize()
    result={'kind':'e2b_actual_native_density_rows_v1','physical_gpu':2,'uuid':UUIDS[2],'torch':torch.__version__,
        'GPU_name':torch.cuda.get_device_name(0),'rows':rows,'all_passed':bool(rows) and all(r['passed'] for r in rows),
        'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved(),
        'optimizer_steps':0,'CUDA_visible':os.environ['CUDA_VISIBLE_DEVICES'],'cpu_affinity':sorted(os.sched_getaffinity(0)),
        'resident_actor_adapter_bytes_verified':False,'effective_sampler_tap_measured':False,
        'scope':'HTTP raw generated/native prompt/nativeTorch BF16-before-FP32 correspondence; no GRPO update, behavior-sampler tap, quality or32k capacity claim'}
    write(output,result)


def controller(packet,output):
    packet_gate(packet);require(os.environ.get('CUDA_VISIBLE_DEVICES')==','.join(UUIDS[i] for i in (0,2)),'Queue must expose exact selected UUIDs')
    require(set(range(12)).issubset(os.sched_getaffinity(0)),'Parent must assign CPU0–11')
    fds=inherited_leases((0,2));os.sched_setaffinity(0,packet['learner_cores']);parent=os.getpid()
    ctypes.CDLL(None).prctl(36,1,0,0,0)
    output=Path(output);output.mkdir(exist_ok=True);began=time.monotonic();process=None;native_process=None
    record={'kind':'e2b_actual_actor_native_density_v1','status':'starting','sources':packet['source_sha256'],
        'gpus':[0,2],'GPU6_excluded':True,'server_recipe':packet['actor'],'server_recipe_override':'--enforce-eager diagnostic, no training speed claim',
        'cpu_partition':{'server':packet['server_cores'],'learner':packet['learner_cores']},'thresholds':packet['thresholds']}
    baseline=sample(LAB);baseline_mib={i:baseline['gpus'][i]['memory_mib'] for i in (0,2)}
    graphics={i:{o['pid'] for o in baseline['gpus'][i]['owners'] if o['type']=='G'} for i in (0,2)}
    record['baseline_resource_snapshot']=baseline
    record['peak_resources']={'aggregate_RSS_bytes':0,'added_GPU_memory_mib':{'0':0,'2':0}}
    def gate():
        require(time.monotonic()-began<570,'Diagnostic inner wall budget exceeded')
        processes=tree(parent);rss=sum(row['rss'] for row in processes.values())
        record['peak_resources']['aggregate_RSS_bytes']=max(record['peak_resources']['aggregate_RSS_bytes'],rss)
        require(rss<=48*2**30,'Diagnostic aggregate RAM exceeded48GiB')
        roles={**{pid:packet['server_cores'] for pid in tree(process.pid) if process is not None},
            **({pid:packet['learner_cores'] for pid in tree(native_process.pid)} if native_process is not None else {}),parent:packet['learner_cores']} if process is not None else {parent:packet['learner_cores']}
        for pid in processes:
            for task in Path(f'/proc/{pid}/task').glob('*'):
                try:require(os.sched_getaffinity(int(task.name)).issubset(roles.get(pid,list(range(12)))),'Diagnostic thread escaped declared CPU partition')
                except ProcessLookupError:pass
        snapshot=sample(LAB);require(not snapshot['active_lab_jobs'],'Lab admission changed')
        for i,cap in ((0,30000),(2,22528)):
            added=snapshot['gpus'][i]['memory_mib']-baseline_mib[i]
            record['peak_resources']['added_GPU_memory_mib'][str(i)]=max(record['peak_resources']['added_GPU_memory_mib'][str(i)],added)
            require(added<=cap,'Added GPU memory cap exceeded')
            for owner in snapshot['gpus'][i]['owners']:
                require(owner['type']=='G' and owner['pid'] in graphics[i] or owner['pid'] in processes,'Foreign GPU owner appeared')
        return snapshot
    def http(path,body=None,timeout=5):
        gate();data=None if body is None else json.dumps(body,separators=(',',':')).encode()
        req=urllib.request.Request(packet['actor']['endpoint']+path,data=data,headers={'Content-Type':'application/json'})
        with urllib.request.urlopen(req,timeout=timeout) as response:raw=response.read();value=json.loads(raw)
        return value,raw.decode()
    def terminate(sig,frame):raise RuntimeError('Parent requested diagnostic termination')
    signal.signal(signal.SIGTERM,terminate)
    try:
        gate()
        argv=[*packet['actor']['argv'],'--enforce-eager']
        if packet.get('adapter'):argv+=['--lora-modules',packet['adapter']['alias']+'='+packet['adapter']['directory']]
        environment={**clean_env(),**packet['actor']['environment'],'PYTHONDONTWRITEBYTECODE':'1'}
        with (output/'actor.log').open('x') as log:
            process=subprocess.Popen(argv,env=environment,stdout=log,stderr=subprocess.STDOUT,pass_fds=fds,
                start_new_session=True,preexec_fn=lambda:child_caps(packet['server_cores'],parent))
            record['actor_pid']=process.pid;record['actor_argv']=argv
            ready=time.monotonic()+300
            while True:
                require(process.poll() is None,'Actor terminated before readiness')
                require(time.monotonic()<ready,'Actor ready deadline exceeded')
                try:models,raw=http('/models')
                except (urllib.error.URLError,TimeoutError):time.sleep(.25);continue
                break
            aliases={m['id'] for m in models['data']};wanted={'gemma-4-E2B-it'}|({packet['adapter']['alias']} if packet.get('adapter') else set())
            require(wanted.issubset(aliases),'Actual actor model/adapter aliases absent')
            write(output/'actual-models.json',models);record['actor_ready_seconds']=time.monotonic()-began
            cases=[];fixture=json.loads(Path(packet['inputs']).read_text())
            for mode,alias in [('base','gemma-4-E2B-it')]+([('adapter',packet['adapter']['alias'])] if packet.get('adapter') else []):
                for case in fixture['cases']:
                    body=request_body(case,alias);response,raw=http('/completions',body,60);parsed=parse_response(body,response)
                    write(output/f'{mode}-{case["name"]}-sample.json',{'request':body,'response_utf8':raw,'response_sha256':hashlib.sha256(raw.encode()).hexdigest()})
                    generated=parsed['generated_token_ids'];echo_body=request_body(case,alias,echo=True,sampled=generated)
                    response,raw=http('/completions',echo_body,60);echo=parse_response(echo_body,response)
                    write(output/f'{mode}-{case["name"]}-prompt.json',{'request':echo_body,'response_utf8':raw,'response_sha256':hashlib.sha256(raw.encode()).hexdigest()})
                    prefix=len(case['input_ids']);ids=case['input_ids']+generated;old=[None]*prefix+parsed['raw_generated_logprobs']
                    cases.append({'mode':mode,'case':case['name'],'segment':{'input_ids':ids,'action_mask':[False]*prefix+[True]*len(generated),
                        'old_logprobs':old,'resum_segment_index':case['resum_segment_index']},'actor_generated_logprobs':parsed['raw_generated_logprobs'],
                        'actor_prompt_logprobs':echo['raw_prompt_logprobs'][prefix:],'sample_response_id':parsed['response_id'],'echo_response_id':echo['response_id']})
            write(output/'actual-cases.json',cases)
            env={**clean_env(),'CUDA_VISIBLE_DEVICES':UUIDS[2],'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1',
                'OMP_NUM_THREADS':'4','MKL_NUM_THREADS':'4','OPENBLAS_NUM_THREADS':'4','PYTHONDONTWRITEBYTECODE':'1'}
            command=[str(ROOT/'benchmarks/.venv/bin/python'),str(Path(__file__).resolve()),'--learner',
                '--packet',packet['_packet_path'],'--input',str(output/'actual-cases.json'),'--output',str(output/'native.json')]
            with (output/'native.log').open('x') as native_log:
                native_process=subprocess.Popen(command,env=env,stdout=native_log,stderr=subprocess.STDOUT,pass_fds=fds,
                    start_new_session=True,preexec_fn=lambda:child_caps(packet['learner_cores'],parent))
                while native_process.poll() is None:gate();time.sleep(.2)
                require(native_process.returncode==0,'Native learner diagnostic failed')
            result=json.loads((output/'native.json').read_text());record['native']=result
            record['expected_rows']=len(cases);record['completed_rows']=len(result['rows'])
            record['status']='density_pilot_pass' if result['all_passed'] and len(result['rows'])==len(cases) else 'density_pilot_rejected'
    except Exception as exc:
        record.update(status='failed',error=f'{type(exc).__name__}: {exc}')
    finally:
        signal.signal(signal.SIGTERM,signal.SIG_IGN)
        record['stopped_owned_processes']=stop_owned((native_process,process))
        record['wall_seconds']=time.monotonic()-began;record['final_resource_snapshot']=sample(LAB)
        record['resident_actor_adapter_bytes_verified']=False;record['effective_sampler_tap_measured']=False
        record['scope']='Actual sampled diagnostic token actions/HTTP native prompt scores vs same represented inputs nativeTorch; no reward/rollout/training/quality or32k admission'
        write(output/'density-diagnostic.json',record)
    print(json.dumps({'status':record['status'],'output':str(output/'density-diagnostic.json')}))
    return 0 if record['status']=='density_pilot_pass' else 1


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--packet',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--input',type=Path);parser.add_argument('--learner',action='store_true')
    args=parser.parse_args();packet=json.loads(args.packet.read_text());packet['_packet_path']=str(args.packet.resolve());packet_gate(packet)
    if args.learner:learner(packet,args.input,args.output)
    else:raise SystemExit(controller(packet,args.output))


if __name__=='__main__':main()
