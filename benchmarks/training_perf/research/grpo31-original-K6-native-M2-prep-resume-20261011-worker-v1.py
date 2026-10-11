"""Two original first-ACTING bodies, once each, inside an admitted M2 lifecycle.

This caller does not launch an actor, mint authority or certify native batching.
The owning parent must supply original own.identity and later validate native
request/worker/terminal receipts. Host timings include HTTP submission/response.
"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import threading
import time
from types import ModuleType
import urllib.request

ROOT=Path('/home/kd/Desktop/proj/gemma_swe')
H=ROOT/'benchmarks/training_perf/research'
PREFIX='grpo31-original-K6-native-M2-prep-resume-20261011-'
OPERANDS=H/(PREFIX+'operands-v1.json')
OPERANDS_SHA='8939e5b0f680611d226a511e232ddd3926f81bc7f8ac3c1fcd18df15c3477730'
BODY_SHAS=('2a0747b8d6a70d9bc489ac86311ae38d4c6e5bc737b748ed1c249f9894a55b71','bf05dca9ce5629230a61c0e999e1ddbd52b370f9cb20e7d37c9d49cea15f8e70')
OWNER_KEYS=('unit','main_pid','main_start_ticks','invocation_id','control_group')
RESPONSE_CAP=2**21
CANDIDATE=H/(PREFIX+'candidate-v1.py')
CANDIDATE_SHA='143fefcec785c39026bb0b462a178b84f04ba45c4ca2a57dac9487b0d399b3eb'
_candidate=None

def require(ok,message):
    if not ok:raise ValueError(message)

def sha(raw):return hashlib.sha256(raw).hexdigest()

def native_argv(identity,port):
    global _candidate
    if _candidate is None:
        require(CANDIDATE.resolve()==CANDIDATE and CANDIDATE.stat().st_size==3888,'Exact private native argv provider metadata')
        raw=CANDIDATE.read_bytes();require(sha(raw)==CANDIDATE_SHA,'Exact private native argv provider bytes')
        _candidate=ModuleType('_grpo31_native_M2_argv_v1');_candidate.__file__=str(CANDIDATE)
        exec(compile(raw,str(CANDIDATE),'exec'),vars(_candidate))
    return _candidate.actor_argv(identity,port)

def bodies(raw):
    require(len(raw)==26790 and sha(raw)==OPERANDS_SHA,'Exact original first two source slices')
    data=json.loads(raw);require(data['screen_only_indices']==[0,1] and data['group_size']==6 and data['policy_version']=='base','Unchanged K6 source cohort')
    rows=data['requests'];require(len(rows)==2,'Exactly first two requests')
    result=[]
    for index,row in enumerate(rows):
        body=row['original_body_utf8'].encode();value=json.loads(body)
        require(row['attempt_index']==index and row['seed']==value['seed']==2026092900+index and len(body)==10981 and sha(body)==BODY_SHAS[index],'Untouched original body/seed/order')
        require(value['model']=='gemma-4-31b-it-qat-w4a16-ct' and value['max_tokens']==2048 and value['temperature']==value['top_p']==1 and value['top_k']==value['min_p']==0 and value['n']==1 and value['stream'] is False,'Original native model/cap/sampler')
        result.append(body)
    return result

def guard(manifest,manifest_ref,owner,rendered,capacity):
    """Records already content-bound by the new root-owned parent authority."""
    require(type(manifest)is dict and type(owner)is dict and type(rendered)is list and type(capacity)is dict,'Root-bound M2 metadata records')
    require(type(manifest_ref)is dict and set(manifest_ref)=={'path','bytes','sha256'} and manifest_ref['path']==str(ROOT/'grpo_workstation_lab/experiments'/manifest['id']/'manifest.json') and type(manifest_ref['bytes'])is int and 0<manifest_ref['bytes']<=2**21 and type(manifest_ref['sha256'])is str and len(manifest_ref['sha256'])==64,'External completed manifest content reference; no self-hash')
    args=manifest['actor_argv'];expected={'--pipeline-parallel-size':'1','--tensor-parallel-size':'1','--max-model-len':'32768','--max-num-seqs':'2','--max-num-batched-tokens':'1024','--block-size':'16','--kv-cache-memory-bytes':'4831838208','--max-lora-rank':'32','--lora-dtype':'bfloat16','--logprobs-mode':'raw_logprobs'}
    ports=manifest['resource_request']['ports'];require(type(ports)is list and len(ports)==1 and args==native_argv(manifest['id'],ports[0]),'Full original native argv except declared M2 literal')
    require(all(args.count(key)==1 and args[args.index(key)+1]==value for key,value in expected.items()) and '--no-async-scheduling' in args,'Declared M2 only; original context/KV/native sampler')
    require(manifest['native_M2_root_binding']['single_M1_observer_disabled'] is True and manifest['native_M2_root_binding']['original_K6_indices']==[0,1] and manifest['native_M2_root_binding']['policy_version']=='base','Fresh explicit M2 cohort binding; no M1 observer')
    require(owner['unit']==manifest['unit'] and type(owner['main_pid'])is int and owner['main_pid']>1 and all(key in owner for key in OWNER_KEYS),'Original actual owner schema')
    require(len(rendered)==2,'Fresh native rendered witnesses for both original bodies')
    for index,row in enumerate(rendered):
        require(row['attempt_index']==index and row['body_sha256']==BODY_SHAS[index] and row['seed']==2026092900+index and row['actor_manifest']==manifest_ref and row['owner_invocation_id']==owner['invocation_id'],'Fresh rendering binds exact body/current actor')
        require(type(row['prompt_token_count'])is int and 0<row['prompt_token_count']+2048+256<=32768 and type(row['prompt_ids_sha256'])is str and len(row['prompt_ids_sha256'])==64,'Original token ceiling; fresh rendered ID identity')
    require(capacity['KV_pool_bytes']==4831838208 and capacity['max_num_seqs']==2 and capacity['max_model_len']==32768 and capacity['max_num_batched_tokens']==1024 and capacity['shared_layer_count']==0,'Actual native M2/cache/config witness')
    require(capacity['actor_manifest']==manifest_ref and capacity['owner_invocation_id']==owner['invocation_id'] and capacity['rendered_prompt_ids_sha256']==[r['prompt_ids_sha256'] for r in rendered],'Capacity/current owner/render join')
    require(capacity['native_group_pages_verified'] is True and capacity['actual_model_graph_workspace_fit_verified'] is True and capacity['no_CPU_staging'] is True and capacity['actual_resolved_layout'] in ('uniform_page','block_outermost_packed'),'Root actual capacity prerequisites; no source-only fit promotion')
    require(type(capacity['required_request_pool_blocks'])is list and len(capacity['required_request_pool_blocks'])==2 and all(type(n)is int and n>0 for n in capacity['required_request_pool_blocks']) and type(capacity['free_pool_blocks'])is int and sum(capacity['required_request_pool_blocks'])<=capacity['free_pool_blocks'],'Both original capped contexts fit observed native pages')

def run_pair(manifest,manifest_ref,owner,rendered,capacity,*,owner_gate,output,request_timeout_seconds=30):
    """Owning parent calls once AFTER fresh root M2 authority/startup/readiness.

    owner_gate is the unchanged original own.identity(ops, unit, allowed argv,
    invocation=...) closure. No new actor authority is issued here.
    """
    guard(manifest,manifest_ref,owner,rendered,capacity)
    require(callable(owner_gate) and type(request_timeout_seconds)is int and request_timeout_seconds==30,'Root parent original owner gate and bounded diagnostic request screen')
    manifest_path=Path(manifest_ref['path']);require(manifest_path.resolve()==manifest_path and manifest_path.stat().st_size==manifest_ref['bytes'],'Canonical bounded actor manifest')
    manifest_raw=manifest_path.read_bytes();require(sha(manifest_raw)==manifest_ref['sha256'] and json.loads(manifest_raw)==manifest,'Exact admitted actor manifest bytes')
    output=Path(output);require(output==ROOT/'grpo_workstation_lab/experiments'/manifest['id']/'native-M2-first-two' and output.resolve()==output and not output.exists(),'Fresh exact owned output; no repeated invocation')
    require(OPERANDS.resolve()==OPERANDS and OPERANDS.stat().st_size==26790,'Canonical bounded original operands')
    original=bodies(OPERANDS.read_bytes());saved={key:owner[key] for key in OWNER_KEYS}
    def same_owner():
        live=owner_gate();require({key:live[key] for key in OWNER_KEYS}==saved,'Exact original owner throughout paired requests')
    same_owner();output.mkdir(mode=0o700)
    port=manifest['resource_request']['ports'][0];require(type(port)is int and 1024<=port<=65535,'Admitted native loopback port')
    barrier=threading.Barrier(2,timeout=10)
    def request(index):
        body=original[index];path=output/('response-'+str(index)+'.json')
        row=dict(attempt_index=index,seed=2026092900+index,request_body_sha256=sha(body),POST_attempts=0,host_started_ns=None,host_finished_ns=None,status='failed')
        try:
            same_owner();barrier.wait();row['host_started_ns']=time.monotonic_ns();row['POST_attempts']=1
            req=urllib.request.Request('http://127.0.0.1:'+str(port)+'/v1/chat/completions',data=body,headers={'Content-Type':'application/json'},method='POST')
            with urllib.request.urlopen(req,timeout=request_timeout_seconds) as response:
                require(response.status==200,'One original POST must complete200')
                raw=response.read(RESPONSE_CAP+1);require(0<len(raw)<=RESPONSE_CAP,'Bounded complete original response')
            value=json.loads(raw);require(type(value)is dict and type(value.get('id'))is str and len(value['choices'])==1,'Native response identity/one original completion')
            tokens=value['choices'][0]['token_ids'];prompt=value['prompt_token_ids']
            require(type(tokens)is list and len(tokens)<=2048 and all(type(t)is int and t>=0 for t in tokens) and len(prompt)==rendered[index]['prompt_token_count'],'Original response cap and freshly rendered length')
            prompt_raw=json.dumps(prompt,separators=(',',':')).encode();require(sha(prompt_raw)==rendered[index]['prompt_ids_sha256'],'Native response retains fresh rendered IDs')
            with path.open('xb') as stream:stream.write(raw)
            row.update(status='HTTP_completed_unqualified',response=dict(path=str(path),bytes=len(raw),sha256=sha(raw)),external_request_id=value['id'],completion_tokens=len(tokens))
        except Exception as error:row.update(error_type=type(error).__name__,error=str(error),POST_not_retried=True)
        finally:row['host_finished_ns']=time.monotonic_ns()
        return row
    with ThreadPoolExecutor(max_workers=2) as pool:rows=list(pool.map(request,(0,1)))
    same_owner();require(rows[0].get('external_request_id')!=rows[1].get('external_request_id') or any(r['status']=='failed' for r in rows),'Independent native external request identities')
    starts=[r['host_started_ns'] for r in rows if r['host_started_ns']is not None];ends=[r['host_finished_ns'] for r in rows]
    result=dict(schema='grpo31_original_K6_native_M2_first_two_HTTP_screen_v1',rows=rows,owner_identity=saved,host_cohort_makespan_seconds=(max(ends)-min(starts))/1e9 if starts else None,all_six_original_attempts_still_denominator=True,episode_replay=False,native_M2_sampled_rows_verified=None,native_tokens_and_density_join_verified=None,batched_numerical_qualified=False,whole_GRPO_cycle_qualified=False,performance_gain_qualified=False)
    with (output/'result.json').open('x') as stream:json.dump(result,stream,sort_keys=True,indent=2);stream.write('\n')
    return result

if __name__=='__main__':print('DEFAULT_OFF: root-owned M2 lifecycle must bind manifest/owner/render/cache and call run_pair once')
