"""Bounded actual chat512 diagnostic; root queue owns actor0/native2 leases."""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time
import urllib.error
import urllib.request
import uuid

from e2b_actor_density_v1 import (ROOT,LAB,UUIDS,require,sha,write,inherited_leases,
    child_caps,stop_owned,clean_env,sample,packet_gate)
from e2b_actor_density_v6 import validate_head_witness
from e2b_actor_chat_entry_v1 import SERVING_SHA
from e2b_owner_snapshot_v2 import check_owners
from e2b_chat_fp32_attention_v1_protocol import (ARITHMETIC,DENSITY,request_body,
    captured_segment,validate_observed_density)

HERE=Path(__file__).resolve().parent


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--packet',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    packet=json.loads(args.packet.read_text());original=packet['original_packet'];packet_gate(original)
    for path,digest in packet['source_sha256'].items():require(sha(path)==digest,'Frozen source changed: '+path)
    cores=sorted(os.sched_getaffinity(0));require(len(cores)==12,'Twelve inherited queue cores required')
    require(os.environ['CUDA_VISIBLE_DEVICES']==','.join(UUIDS[i] for i in (0,2)),'Only actor0/native2 visible')
    actor_cores,native_cores=cores[:8],cores[8:];fds=inherited_leases((0,2));parent=os.getpid()
    ctypes.CDLL(None).prctl(36,1,0,0,0);output=args.output;output.mkdir(exist_ok=True)
    started=time.monotonic();baseline=sample(LAB);actor=native=None;rows=[]
    record={'schema':'e2b_actual_chat_FP32_attention_diagnostic_v3','status':'starting',
        'arithmetic_mode':ARITHMETIC,'gpus':[0,2],'GPU6_excluded':True,'CPU_affinity':cores,
        'actor_cores':actor_cores,'native_cores':native_cores,'source_sha256':packet['source_sha256'],
        'baseline_resource_snapshot':baseline,'peak_RSS_bytes':0,'peak_added_GPU_memory_mib':{'0':0,'2':0},
        'requested_max_tokens':512,'rows':rows,'resident_witnesses':[],'optimizer_steps':0,'fresh_compactor_generation':False}
    def gate():
        require(time.monotonic()-started<=220,'220s inner diagnostic deadline exceeded')
        snapshot,processes=check_owners(parent,(0,2),baseline,output,graphics_exception=packet['graphics_session'])
        require(not snapshot['active_lab_jobs'],'Lab admission changed')
        rss=sum(p['rss'] for p in processes.values());record['peak_RSS_bytes']=max(record['peak_RSS_bytes'],rss)
        require(rss<=64*2**30,'64GiB declared host budget exceeded')
        for i,cap in ((0,30000),(2,22528)):
            added=snapshot['gpus'][i]['memory_mib']-baseline['gpus'][i]['memory_mib']
            record['peak_added_GPU_memory_mib'][str(i)]=max(record['peak_added_GPU_memory_mib'][str(i)],added)
            require(added<=cap,'Declared GPU memory cap exceeded')
        for pid in processes:
            for task in Path(f'/proc/{pid}/task').glob('*'):
                try:require(os.sched_getaffinity(int(task.name)).issubset(cores),'Owned thread escaped CPU lease')
                except ProcessLookupError:pass
    endpoint=original['actor']['endpoint']
    def http(path,body=None,timeout=5):
        gate();base=endpoint if path.startswith('/v1/') else endpoint.removesuffix('/v1')
        url=base+path.removeprefix('/v1') if path.startswith('/v1/') else base+path
        request=urllib.request.Request(url,data=None if body is None else json.dumps(body,separators=(',',':')).encode(),headers={'Content-Type':'application/json'})
        try:
            with urllib.request.urlopen(request,timeout=timeout) as response:raw=response.read().decode();value=json.loads(raw)
        except urllib.error.HTTPError as error:
            raw=error.read().decode(errors='replace');write(output/f'http-error-{len(list(output.glob("http-error-*.json")))}.json',
                {'path':path,'request':body,'status':error.code,'response_utf8':raw,'response_sha256':hashlib.sha256(raw.encode()).hexdigest()});raise
        gate();return value,raw
    def rpc(method,arguments,name):
        value,raw=http('/collective_rpc',{'method':method,'args':arguments,'kwargs':{},'timeout':30},35)
        write(output/(name+'.json'),{'method':method,'args':arguments,'response_utf8':raw,'response_sha256':hashlib.sha256(raw.encode()).hexdigest()})
        require(len(value['results'])==1 and isinstance(value['results'][0],dict),'TP1 actual RPC required')
        return value['results'][0]
    signal.signal(signal.SIGTERM,lambda *unused:(_ for _ in ()).throw(RuntimeError('Root stopped diagnostic')))
    try:
        gate();argv=[str(ROOT/'benchmarks/.venv/bin/python'),str(HERE/'e2b_actor_chat_entry_v1.py'),*original['actor']['argv'][1:]]
        overrides=list(original['actor_overrides']);index=overrides.index('--worker-extension-cls')
        overrides[index+1]='e2b_cycle_runtime_witness_v1.CycleWitness';adapter=original['adapter']
        argv+=overrides+['--lora-modules',adapter['alias']+'='+adapter['directory']]
        terminal_dir=output/'engine-terminals'
        env={**clean_env(),**original['actor']['environment'],**original['actor_extra_environment'],
            'CUDA_VISIBLE_DEVICES':UUIDS[0],'PYTHONDONTWRITEBYTECODE':'1','E2B_ACTOR_TERMINAL_DIR':str(terminal_dir)}
        with (output/'actor.log').open('x') as log:
            actor=subprocess.Popen(argv,env=env,stdout=log,stderr=subprocess.STDOUT,pass_fds=fds,
                start_new_session=True,preexec_fn=lambda:child_caps(actor_cores,parent))
            record.update(actor_pid=actor.pid,actor_argv=argv)
            while True:
                require(actor.poll() is None and time.monotonic()-started<=75,'Actor readiness failed')
                try:models,raw=http('/v1/models',timeout=2)
                except (urllib.error.URLError,TimeoutError):time.sleep(.2);continue
                break
            write(output/'models.json',models);record['ready_seconds']=time.monotonic()-started
            head=validate_head_witness(rpc('e2b_cycle_runtime_witness_v1',[],'realized-head'),original)
            fixture=json.loads(Path(original['inputs']).read_text())
            require(fixture['synthetic_prompt_fixture'] and not fixture['contains_dataset_tasks'],'Existing harmless fixture required')
            for mode,case in zip(('base','adapter'),fixture['cases']):
                name=mode+'-'+case['name'];alias='gemma-4-E2B-it' if mode=='base' else adapter['alias']
                body=request_body(case,alias,'e2b-'+uuid.uuid4().hex);external='chatcmpl-'+body['request_id']
                token_body={k:body[k] for k in ('model','messages','tools','chat_template_kwargs')}
                tokens,raw=http('/tokenize',token_body);write(output/(name+'-tokenize.json'),{'request':token_body,'response_utf8':raw,'response_sha256':hashlib.sha256(raw.encode()).hexdigest()})
                require(tokens['count']==len(tokens['tokens']) and tokens['tokens']==case['input_ids'] and
                    len(tokens['tokens'])+512<=32768,'Live chat template IDs changed')
                digest=hashlib.sha256(json.dumps(tokens['tokens'],separators=(',',':')).encode()).hexdigest()
                arm=rpc('e2b_begin_distribution_witness',[external,digest,'' if mode=='base' else alias,
                    '' if mode=='base' else adapter['directory'],512],name+'-arm')
                require(arm['armed'] and arm['worker_pid']==head['worker_pid'],'Current worker arm differs')
                response,raw=http('/v1/chat/completions',body,60)
                write(output/(name+'-http.json'),{'request':body,'response_utf8':raw,'response_sha256':hashlib.sha256(raw.encode()).hexdigest(),'HTTP_status':200})
                witness=rpc('e2b_take_distribution_witness',[external],name+'-sampler')
                terminal_path=terminal_dir/(response['id']+'.json');terminal=json.loads(terminal_path.read_text())
                require(terminal['API_server_pid']==actor.pid and terminal['observer_source_sha256']==sha(HERE/'e2b_actor_chat_entry_v1.py') and
                    terminal['serving_source_sha256']==SERVING_SHA,'Actual original API terminal observer binding differs')
                segment=captured_segment(body,response,terminal,case);scores=[v for v in segment['old_logprobs'] if v is not None]
                adapter_ids={s['lora_id'] for s in witness['steps']}
                require(len(adapter_ids)==1,'One actual adapter epoch required');adapter_id=next(iter(adapter_ids))
                identity={'arithmetic_mode':ARITHMETIC,'sampler_contract':DENSITY,'head_dtype':'float32',
                    'actor_worker_pid':head['worker_pid'],'actor_uuid':UUIDS[0],
                    'adapter_sha256':None if mode=='base' else adapter['export']['safetensors_file_sha256'],
                    'actor_alias':alias,'adapter_id':adapter_id}
                validate_observed_density(witness=witness,prompt_ids=case['input_ids'],
                    returned_ids=segment['input_ids'][len(case['input_ids']):],old_logprobs=scores,
                    finish_reason=terminal['finish_reason'],stop_reason=terminal['stop_reason'],seed=case['seed'],identity=identity,request_id=external)
                if mode=='adapter':
                    resident=rpc('e2b_resident_adapter_witness',[adapter['directory'],adapter['export']['safetensors_file_sha256'],adapter_id],name+'-resident')
                    require(resident['actual_adapter_bytes_loaded'] and resident['actual_nonzero_B_bytes_loaded'] and
                        resident['worker_pid']==head['worker_pid'] and resident['adapter_projection_count']==50,'Actual nonzero resident bytes unverified')
                    record['resident_witnesses'].append(resident)
                rows.append({'mode':mode,'case':case['name'],'identity':identity,'request_id':external,
                    'prompt_tokens':len(case['input_ids']),'generated_tokens':len(scores),'requested_max_tokens':512,
                    'segment':segment,'actor_scores':scores,'finish_reason':terminal['finish_reason'],'stop_reason':terminal['stop_reason'],
                    'terminal_source':str(terminal_path),'sampler_source':str(output/(name+'-sampler.json'))})
            record['realized_head_after']=validate_head_witness(rpc('e2b_cycle_runtime_witness_v1',[],'realized-head-after'),original,head['worker_pid'])
        record['actor_stopped_before_native']=stop_owned((actor,));actor=None;gate()
        write(output/'actual-chat-cases.json',rows)
        native_env={**clean_env(),'CUDA_VISIBLE_DEVICES':UUIDS[2],'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1',
            'OMP_NUM_THREADS':'4','MKL_NUM_THREADS':'4','OPENBLAS_NUM_THREADS':'4','PYTHONDONTWRITEBYTECODE':'1'}
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(HERE/'e2b_chat_fp32_attention_v1_native.py'),
            '--packet',str(args.packet),'--input',str(output/'actual-chat-cases.json'),'--output',str(output/'native.json')]
        with (output/'native.log').open('x') as log:
            native=subprocess.Popen(command,env=native_env,stdout=log,stderr=subprocess.STDOUT,pass_fds=fds,
                start_new_session=True,preexec_fn=lambda:child_caps(native_cores,parent))
            while native.poll() is None:gate();time.sleep(.2)
        require(native.returncode==0,'Native diagnostic failed');record['native']=json.loads((output/'native.json').read_text())
        record['status']='two_chat_density_pass' if record['native']['all_passed'] else 'two_chat_density_rejected'
    except Exception as error:record.update(status='failed',error=type(error).__name__+': '+str(error))
    finally:
        signal.signal(signal.SIGTERM,signal.SIG_IGN);record['stopped_owned_processes']=stop_owned((native,actor))
        record['worker_seconds']=time.monotonic()-started;record['final_resource_snapshot']=sample(LAB)
        record['scope']='Two actual chat routes: base ordinary and nonzero adapter summary-conditioned harmless fixture; max512 bound and actual natural counts. No fresh compactor, K6, reward/update, training quality or all-context density claim.'
        record['wholecycle_admission']=False;write(output/'chat-density.json',record)
    print(json.dumps({'status':record['status'],'output':str(output/'chat-density.json')}))
    raise SystemExit(0 if record['status']=='two_chat_density_pass' else 1)


if __name__=='__main__':main()
