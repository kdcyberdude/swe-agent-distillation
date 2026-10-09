"""Matched FP32-head E2B actor/native diagnostic with actual sampler/resident evidence.

Prospective E2B-only contract; unchanged legacy witnesses and density gates.
No GRPO update, task rollout, reward, quality or32k capacity claim.
"""
import argparse
import ctypes
import hashlib
import json
import math
import os
import re
from pathlib import Path
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from e2b_actor_density_v1 import (HERE,ROOT,LAB,UUIDS,sample,require,sha,write,
    load_module,request_body,parse_response,comparisons,inherited_leases,
    child_caps,tree,stop_owned,clean_env,packet_gate as original_packet_gate)


def packet_gate(packet):
    original_packet_gate(packet)
    require(packet['actor_extra_environment']['VLLM_USE_V2_MODEL_RUNNER']=='0', 'Explicit classic sampler backend required')
    require(packet['arithmetic']=='default_BF16_body_FP32_head_stable_selected_VJP_v3', 'Explicit prospective arithmetic version required')
    proof=json.loads(Path(packet['head_qualification']).read_text())
    require(proof['status']=='component_accuracy_supported' and proof['original_native_selected_scores_reproduced'], 'Qualified same-default-body head proof required')
    body=json.loads(Path(packet['realized_head_qualification']).read_text())
    require(body['status']=='FIXED_PREFILL_HEAD_CORRESPONDENCE_SUPPORTED'
        and body['realized_head']['realized_head_dtype']=='torch.float32', 'Actual realized submodel head proof required')


def validate_head_witness(value,packet,worker_pid=None):
    from e2b_cycle_runtime_witness_v1 import check_realized
    check_realized(value)
    require(value['CUDA_VISIBLE_DEVICES']==UUIDS[0]
        and (worker_pid is None or value['worker_pid']==worker_pid), 'Realized head worker/UUID binding differs')
    require(packet['source_sha256'][value['processor_source']]==value['processor_source_sha256']
        and packet['source_sha256'][str(HERE/'e2b_cycle_runtime_witness_v1.py')]==value['observer_source_sha256'],
        'Realized head installed/observer source differs')
    return value


def terminal_witness(body,parsed,witness,armed):
    require(witness['all_passed'] and witness['worker_pid']==armed['worker_pid'] and
        witness['engine_request_id']=='cmpl-'+body['request_id']+'-0' and
        witness['CUDA_VISIBLE_DEVICES']==UUIDS[0], 'Actual worker/request/UUID witness differs')
    require(re.fullmatch(re.escape(witness['engine_request_id'])+r'-[0-9a-f]{8}',witness['internal_engine_request_id']), 'Observed internal request binding differs')
    steps=witness['steps']
    require(len(steps)==len(parsed['generated_token_ids']) and all(
        s['action_index']==i and s['external_engine_request_id']==witness['engine_request_id'] and s['engine_request_id']==witness['internal_engine_request_id'] and
        s['actual_sampling_seed']==body['seed'] and s['prompt_ids_sha256']==ids_sha(body['prompt']) and
        s['density_basis']=='e2b_observed_neutral_distribution_v2' and
        abs(s['raw_model_logprob']-parsed['raw_generated_logprobs'][i])<=1e-6
        for i,s in enumerate(steps)), 'HTTP/sampler action, seed, prompt or density differs')
    capture=load_module(ROOT/'grpo_workstation_lab/adapters/live_sampler_density_capture_v1.py','_e2b_terminal_sampler')
    return capture.finish_call(steps=steps,returned_ids=parsed['generated_token_ids'],
        finish_reason=parsed['finish_reason'],stop_reason=parsed['stop_reason'],completion_tokens=len(steps))


def ids_sha(ids):return hashlib.sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest()

def learner(packet,input_path,output):
    import torch
    from safetensors.torch import load_file
    require(os.environ['CUDA_VISIBLE_DEVICES']==UUIDS[2] and torch.cuda.device_count()==1,'Learner must expose physicalGPU2 only')
    torch.set_num_threads(4);torch.cuda.set_device(0)
    native=load_module(HERE/'e2b_grpo_native_v3.py','_actual_e2b_density_native')
    policy=native.make_policy(device='cuda:0');policy.eval();cases=json.loads(Path(input_path).read_text())
    base_params={name:p for name,p in policy.named_parameters() if p.requires_grad}
    body_flags=[getattr(owner,key) for owner,key in native.PRECISION_FLAGS]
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
            require([getattr(owner,key) for owner,key in native.PRECISION_FLAGS]==body_flags, 'Head scoring changed body precision flags')
            generated=comparisons(item['actor_generated_logprobs'],scores)
            prompt=comparisons(item['actor_prompt_logprobs'],scores)
            rows.append({'mode':mode,'case':item['case'],'input_ids':list(segment.input_ids),'action_mask':list(segment.action_mask),
                'positions':[i for i,v in enumerate(segment.action_mask) if v],'actor_generated_vs_native':generated,
                'actor_prompt_vs_native':prompt,'passed':generated['passed'] and prompt['passed']})
            if not rows[-1]['passed']:break
        if rows and not rows[-1]['passed']:break
    torch.cuda.synchronize()
    result={'kind':'e2b_actual_native_density_rows_v3','arithmetic':packet['arithmetic'],'body_precision_flags':body_flags,'physical_gpu':2,'uuid':UUIDS[2],'torch':torch.__version__,
        'GPU_name':torch.cuda.get_device_name(0),'rows':rows,'all_passed':bool(rows) and all(r['passed'] for r in rows),
        'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved(),
        'optimizer_steps':0,'CUDA_visible':os.environ['CUDA_VISIBLE_DEVICES'],'cpu_affinity':sorted(os.sched_getaffinity(0)),
        'resident_actor_adapter_bytes_verified':False,'effective_sampler_tap_measured':False,
        'scope':'Same returned actions, unchanged BF16 native body, FP32 head/softcap/logsoftmax; no training, quality or capacity claim'}
    write(output,result)


def controller(packet,output):
    packet_gate(packet);require(os.environ.get('CUDA_VISIBLE_DEVICES')==','.join(UUIDS[i] for i in (0,2)),'Queue must expose exact selected UUIDs')
    require(set(range(12)).issubset(os.sched_getaffinity(0)),'Parent must assign CPU0–11')
    fds=inherited_leases((0,2));os.sched_setaffinity(0,packet['learner_cores']);parent=os.getpid()
    ctypes.CDLL(None).prctl(36,1,0,0,0)
    output=Path(output);output.mkdir(exist_ok=True);began=time.monotonic();process=None;native_process=None
    record={'kind':'e2b_actual_actor_native_density_v6','arithmetic':packet['arithmetic'],'distribution_witnesses':[],'resident_witnesses':[],'status':'starting','sources':packet['source_sha256'],
        'gpus':[0,2],'GPU6_excluded':True,'server_recipe':packet['actor'],'server_recipe_override':packet['actor_overrides'],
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
        endpoint=packet['actor']['endpoint'].removesuffix('/v1') if path=='/collective_rpc' else packet['actor']['endpoint']
        req=urllib.request.Request(endpoint+path,data=data,headers={'Content-Type':'application/json'})
        try:
            with urllib.request.urlopen(req,timeout=timeout) as response:raw=response.read();value=json.loads(raw)
        except urllib.error.HTTPError as error:
            raw=error.read().decode('utf-8',errors='replace')
            write(output/f'http-error-{len(list(output.glob("http-error-*.json")))}.json',
                {'path':path,'request':body,'status':error.code,'response_utf8':raw,
                 'response_sha256':hashlib.sha256(raw.encode()).hexdigest()})
            raise
        return value,raw.decode()
    def rpc(method,args,label):
        value,raw=http('/collective_rpc',{'method':method,'args':[str(a) for a in args],'kwargs':{},'timeout':30},35)
        write(output/(label+'.json'),{'method':method,'args':args,'response_utf8':raw,'response_sha256':hashlib.sha256(raw.encode()).hexdigest()})
        require(len(value.get('results',[]))==1 and isinstance(value['results'][0],dict), 'TP1 RPC response differs')
        return value['results'][0]
    def terminate(sig,frame):raise RuntimeError('Parent requested diagnostic termination')
    signal.signal(signal.SIGTERM,terminate)
    try:
        gate()
        argv=[*packet['actor']['argv'],*packet['actor_overrides']]
        if packet.get('adapter'):argv+=['--lora-modules',packet['adapter']['alias']+'='+packet['adapter']['directory']]
        environment={**clean_env(),**packet['actor']['environment'],**packet['actor_extra_environment'],'PYTHONDONTWRITEBYTECODE':'1'}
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
            head=validate_head_witness(rpc('e2b_cycle_runtime_witness_v1',[],'realized-head'),packet)
            require(head['worker_pid'] in tree(process.pid), 'Realized head belongs to a different actor process')
            record['realized_head_witness']=head
            cases=[];fixture=json.loads(Path(packet['inputs']).read_text())
            for mode,alias in [('base','gemma-4-E2B-it')]+([('adapter',packet['adapter']['alias'])] if packet.get('adapter') else []):
                for case in fixture['cases']:
                    body=request_body(case,alias);body['request_id']='e2b-density-v6-'+mode+'-'+case['name']
                    engine_id='cmpl-'+body['request_id']+'-0'
                    armed=rpc('e2b_begin_distribution_witness',[engine_id,ids_sha(body['prompt']),
                        alias if mode=='adapter' else '',packet['adapter']['directory'] if mode=='adapter' else '',32],mode+'-'+case['name']+'-arm')
                    require(armed['armed'] and armed['engine_request_id']==engine_id,'Actual sampler did not arm')
                    validate_head_witness(head,packet,armed['worker_pid'])
                    response,raw=http('/completions',body,60);parsed=parse_response(body,response)
                    write(output/f'{mode}-{case["name"]}-sample.json',{'request':body,'response_utf8':raw,'response_sha256':hashlib.sha256(raw.encode()).hexdigest()})
                    witness=rpc('e2b_take_distribution_witness',[engine_id],mode+'-'+case['name']+'-sampler')
                    terminal=terminal_witness(body,parsed,witness,armed)
                    record['distribution_witnesses'].append({'mode':mode,'case':case['name'],'witness':witness,
                        'terminal':terminal,'realized_head_witness':head})
                    if mode=='adapter':
                        adapter_ids={s['lora_id'] for s in witness['steps']}
                        require(len(adapter_ids)==1 and None not in adapter_ids and all(s['lora_alias']==alias for s in witness['steps']), 'Sampled adapter binding differs')
                        resident=rpc('e2b_resident_adapter_witness',[packet['adapter']['directory'],
                            packet['adapter']['export']['safetensors_file_sha256'],next(iter(adapter_ids))],mode+'-'+case['name']+'-resident')
                        require(resident['actual_adapter_bytes_loaded'] and resident['actual_nonzero_B_bytes_loaded'] and
                            resident['worker_pid']==armed['worker_pid'] and resident['adapter_projection_count']==50, 'Actual nonzero resident adapter bytes unverified')
                        record['resident_witnesses'].append(resident)
                    generated=parsed['generated_token_ids'];echo_body=request_body(case,alias,echo=True,sampled=generated)
                    response,raw=http('/completions',echo_body,60);echo=parse_response(echo_body,response)
                    write(output/f'{mode}-{case["name"]}-prompt.json',{'request':echo_body,'response_utf8':raw,'response_sha256':hashlib.sha256(raw.encode()).hexdigest()})
                    prefix=len(case['input_ids']);ids=case['input_ids']+generated;old=[None]*prefix+parsed['raw_generated_logprobs']
                    cases.append({'mode':mode,'case':case['name'],'segment':{'input_ids':ids,'action_mask':[False]*prefix+[True]*len(generated),
                        'old_logprobs':old,'resum_segment_index':case['resum_segment_index']},'actor_generated_logprobs':parsed['raw_generated_logprobs'],
                        'actor_prompt_logprobs':echo['raw_prompt_logprobs'][prefix:],'sample_response_id':parsed['response_id'],'echo_response_id':echo['response_id']})
            write(output/'actual-cases.json',cases)
            record['realized_head_after_requests']=validate_head_witness(
                rpc('e2b_cycle_runtime_witness_v1',[],'realized-head-after-requests'),packet,head['worker_pid'])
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
        record['resident_actor_adapter_bytes_verified']=len(record['resident_witnesses'])==2 and all(w['actual_adapter_bytes_loaded'] for w in record['resident_witnesses'])
        record['effective_sampler_tap_measured']=len(record['distribution_witnesses'])==4 and all(w['witness']['all_passed'] for w in record['distribution_witnesses'])
        record['legacy_sampler_contract_changed']=False
        record['scope']='Actual neutral sampler logits/config/returned actions +100 resident adapter tensors, matched FP32 head with default BF16 body. No real task reward, GRPO update, quality or32k admission'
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
