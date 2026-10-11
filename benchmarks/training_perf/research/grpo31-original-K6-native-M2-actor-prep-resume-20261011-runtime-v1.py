"""Native M2 metadata observation and once-only original-request continuation."""
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from types import ModuleType

ROOT=Path('/home/kd/Desktop/proj/gemma_swe');HERE=ROOT/'benchmarks/training_perf/research';ADAPTERS=ROOT/'grpo_workstation_lab/adapters'
P='grpo31-original-K6-native-M2-actor-prep-resume-20261011-';CORE_P='grpo31-original-K6-native-M2-prep-resume-20261011-'
CORE=HERE/(CORE_P+'candidate-v1.py');CORE_SHA='143fefcec785c39026bb0b462a178b84f04ba45c4ca2a57dac9487b0d399b3eb'
CALLER=HERE/(CORE_P+'worker-v1.py');CALLER_SHA='20933560879bf6b00101293d818a2b0918bc2c44d8379ab19d77ad489d54e3ba'
READY=HERE/'grpo31-original-M1-owner-ready-recovery-resume-20261011-runtime-v1.py';READY_SHA='c4fd67b2a605f90d3aa42f1b68b01755e09576201e29438e30d4d6ea240e292c'
PROTOCOL=HERE/'grpo31-original-M1-request-schema-recovery-resume-20261011-runtime-v1.py';PROTOCOL_SHA='b5cb28372adf67553d1658633a8f3778b88e8d0ca1464e3cc1f504c0b00287ef'
TAP=ADAPTERS/'vllm30_v2_capture_tap_v2.py';TAP_SHA='f4430d6c71cbd03272a130c8fee74258c504c6771a489747587f1d050ff43988'

def require(ok,message):
    if not ok:raise ValueError(message)

def digest(raw):return hashlib.sha256(raw).hexdigest()

def frozen(path,sha):
    require(path.resolve()==path and not path.is_symlink() and 0<path.stat().st_size<=2**21,'Canonical bounded source')
    raw=path.read_bytes();require(digest(raw)==sha,'Frozen native M2 provider');return raw

def load(path,sha):
    module=ModuleType('_M2_'+path.stem.replace('-','_'));module.__file__=str(path)
    exec(compile(frozen(path,sha),str(path),'exec'),vars(module));return module

def core():return load(CORE,CORE_SHA)
def support():return load(READY,READY_SHA)
def cleanup_API_preflight():return support().cleanup_API_preflight()
def content_identity(info):return support().content_identity(info)
def content_read(path,info=None,cap=65536):return support().content_read(path,info,cap=cap)

def admission(assembly,manifest):
    extension=manifest['original_native_M2'];require(extension['schema']=='grpo31_original_K6_native_M2_extension_v1','Explicit M2 extension')
    row=assembly.record(extension['admission'],65536)
    require(row['schema']=='grpo31_original_K6_native_M2_runtime_admission_v1' and row['root_authorized_once'] is True and row['source_review_passed'] is True and row['diagnostic_only'] is True and row['policy_version']=='base','Separate fresh root M2 request authority')
    require(row['actor_manifest_path']==str(Path(manifest['resource_request']['artifact_root'])/'manifest.json') and row['startup_admission']==manifest['private_actor_startup']['admission'] and row['private_preparation']==manifest['private_actor_startup']['preparation'],'Current M2 manifest/startup/preparation binding')
    require(row['operands']==dict(path=str(HERE/(CORE_P+'operands-v1.json')),bytes=26790,sha256='8939e5b0f680611d226a511e232ddd3926f81bc7f8ac3c1fcd18df15c3477730') and row['indices']==[0,1] and row['seeds']==[2026092900,2026092901] and row['POST_attempts_per_index']==1 and row['POST_retries']==0 and row['request_wall_seconds']==30,'Untouched original chronological first-two bodies once')
    require(row['single_M1_observer_disabled'] is True and row['original_completion_cap']==2048 and row['native_KV_pool_bytes']==4831838208 and row['native_max_model_len']==32768 and row['actual_fit_qualified'] is False and row['whole_GRPO_cycle_qualified'] is False,'Source-only admission cannot certify fit or quality')
    port=manifest['resource_request']['ports'][0];require(manifest['actor_argv']==core().actor_argv(manifest['id'],port),'Full original native argv except M2')
    return row,extension['admission']

def sampler_source(raw):
    require(digest(raw)==TAP_SHA,'Exact original native sampler tap')
    original=raw.decode()
    seams=(
        ('    runner._grpo_v2_requests[req.req_id] = {','    if params.seed not in (2026092900, 2026092901):\n        raise ValueError("original first-two per-request seed required")\n    runner._grpo_v2_requests[req.req_id] = {'),
        ('        "requested": controls,','        "requested": controls, "native_M2_seed": params.seed,'),
        ('    states = runner.sampler.sampling_states','    _native_M2_cache_witness(runner)\n    runner._native_M2_sampler_step = getattr(runner, "_native_M2_sampler_step", 0) + 1\n    states = runner.sampler.sampling_states'),
        ('        token = int(tokens[row][0])','        if int(states.seeds.np[slot]) != witness["native_M2_seed"] or not bool(states.seeds_set[slot]):\n            raise ValueError("original request seed/slot identity differs")\n        token = int(tokens[row][0])'),
        ('                "row": row, "position": position, "sampled_token_id": token,','                "row": row, "position": position, "sampled_token_id": token,\n                "native_M2_sampler_step": runner._native_M2_sampler_step,\n                "native_M2_seed": int(states.seeds.np[slot]),\n                "native_M2_slot": slot, "native_batch_rows": len(input_batch.req_ids),'),
    )
    changed=original
    for before,after in seams:require(changed.count(before)==1,'One native M2 observation seam');changed=changed.replace(before,after)
    inverse=changed
    for before,after in reversed(seams):inverse=inverse.replace(after,before)
    require(inverse==original,'Whole native sampler inverse except seed/step/cache metadata checks')
    return original,changed

def native_cache_witness(runner):
    """Scalar/config metadata after actual cache initialization, no tensor copies."""
    if getattr(runner,'_native_M2_cache_exported',False):return
    cfg=runner.vllm_config;cache=runner.kv_cache_config
    require(cfg.scheduler_config.max_num_seqs==2 and cfg.scheduler_config.max_num_batched_tokens==1024 and cfg.scheduler_config.async_scheduling is False and cfg.model_config.max_model_len==32768 and cfg.cache_config.kv_cache_memory_bytes==4831838208,'Actual original native M2/cache scheduler config')
    groups=[dict(layer_names=list(g.layer_names),spec_class=type(g.kv_cache_spec).__name__,block_size=g.kv_cache_spec.block_size,page_size_bytes=g.kv_cache_spec.page_size_bytes) for g in cache.kv_cache_groups]
    sizes=[t.size for t in cache.kv_cache_tensors]
    require(type(cache.num_blocks)is int and cache.num_blocks>0 and groups and all(type(n)is int and n>0 for n in sizes) and sum(sizes)<=4831838208,'Actual initialized bounded native KV tensors/config')
    row=dict(schema='grpo31_native_M2_actual_initialized_cache_metadata_v1',pid=os.getpid(),invocation_id=os.environ['INVOCATION_ID'],num_blocks=cache.num_blocks,groups=groups,allocated_KV_tensor_bytes=sizes,KV_pool_bytes=4831838208,max_num_seqs=2,max_num_batched_tokens=1024,max_model_len=32768,actual_free_pool_blocks=None,actual_peak_graph_workspace_bytes=None,actual_fit_qualified=False,no_tensor_contents_read=True)
    out=Path(os.environ['GRPO31_PRIVATE_ACTOR_STARTUP_MANIFEST']).parent/'native-M2'/'initialized-cache.json';raw=(json.dumps(row,sort_keys=True,separators=(',',':'))+'\n').encode()
    require(len(raw)<=65536,'Actual native cache metadata64KiB')
    fd=os.open(out,os.O_CREAT|os.O_EXCL|os.O_WRONLY|os.O_NOFOLLOW,0o600)
    with os.fdopen(fd,'wb') as stream:stream.write(raw);stream.flush();os.fsync(stream.fileno())
    runner._native_M2_cache_exported=True

def helper_provenance():
    c=core();resident_raw=frozen(c.RESIDENT,c.RESIDENT_SHA);_,resident=c.resident_source(resident_raw)
    _,tap=sampler_source(frozen(TAP,TAP_SHA))
    return dict(resident_original_source_sha256=c.RESIDENT_SHA,resident_compiled_source_sha256=digest(resident.encode()),sampler_original_source_sha256=TAP_SHA,sampler_compiled_source_sha256=digest(tap.encode()),native_math_statements_inverse_verified=True,single_M1_observer=False,observation_scope='Existing native sampler copy/receipt instrumentation plus CPU scalar seed/slot/shared-step and cache config metadata; no gain attribution')

def install_native_helpers(assembly):
    sys.path.insert(0,str(ADAPTERS));c=core()
    for name,path,raw in [('vllm30_v2_resident_hook_v5',c.RESIDENT,c.resident_source(frozen(c.RESIDENT,c.RESIDENT_SHA))[1]),('vllm30_v2_capture_tap_v2',TAP,sampler_source(frozen(TAP,TAP_SHA))[1])]:
        require(name not in sys.modules,'Native M2 helper must install before native import/capture')
        module=ModuleType(name);module.__file__=str(path)
        module._native_M2_cache_witness=native_cache_witness;sys.modules[name]=module
        try:exec(compile(raw,str(path)+':private_native_M2','exec'),vars(module))
        except BaseException:sys.modules.pop(name,None);raise
    path=Path(os.environ[assembly.ENV]);manifest,_=assembly.manifest_gate(path,runtime=True)
    record=dict(schema='grpo31_native_M2_private_helper_provenance_v1',manifest_sha256=digest(path.read_bytes()),source=helper_provenance(),invocation_id=os.environ['INVOCATION_ID'],pid=os.getpid())
    output=path.parent/'native-M2'/('private-imports-'+str(os.getpid())+'.json')
    fd=os.open(output,os.O_CREAT|os.O_EXCL|os.O_WRONLY|os.O_NOFOLLOW,0o600)
    with os.fdopen(fd,'w') as stream:json.dump(record,stream,sort_keys=True);stream.write('\n');stream.flush();os.fsync(stream.fileno())

def deferred_caller():
    """Explicit owned successor: observe real rendering/cache AFTER native POST."""
    raw=frozen(CALLER,CALLER_SHA);original=raw.decode();tree=ast.parse(original)
    guard_node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='guard')
    old_guard=ast.get_source_segment(original,guard_node)
    replacement='''def guard(manifest,manifest_ref,owner,rendered,capacity):
    require(rendered is None and capacity is None,'Deferred native evidence; no fabricated fit/render prereq')
    require(manifest['actor_argv']==native_argv(manifest['id'],manifest['resource_request']['ports'][0]),'Full original native M2 argv')
    require(manifest['native_M2_root_binding']==dict(single_M1_observer_disabled=True,original_K6_indices=[0,1],policy_version='base'),'Exact new root M2 cohort')
    require(manifest_ref['path']==str(ROOT/'grpo_workstation_lab/experiments'/manifest['id']/'manifest.json') and 0<manifest_ref['bytes']<=2**21 and len(manifest_ref['sha256'])==64,'Completed external manifest content reference')
    require(owner['unit']==manifest['unit'] and owner['main_pid']>1 and all(key in owner for key in OWNER_KEYS),'Original current owner schema')'''
    before="require(type(tokens)is list and len(tokens)<=2048 and all(type(t)is int and t>=0 for t in tokens) and len(prompt)==rendered[index]['prompt_token_count'],'Original response cap and freshly rendered length')"
    after="require(type(tokens)is list and 0<len(tokens)<=2048 and all(type(t)is int and t>=0 for t in tokens) and type(prompt)is list and prompt and all(type(t)is int and t>=0 for t in prompt) and len(prompt)+2048+256<=32768,'Original response cap and native actual rendered prompt')"
    old_digest="prompt_raw=json.dumps(prompt,separators=(',',':')).encode();require(sha(prompt_raw)==rendered[index]['prompt_ids_sha256'],'Native response retains fresh rendered IDs')"
    new_digest="prompt_raw=json.dumps(prompt,separators=(',',':')).encode();row.update(native_prompt_ids_sha256=sha(prompt_raw),native_prompt_token_count=len(prompt))"
    old_header="headers={'Content-Type':'application/json'}";new_header="headers={'Content-Type':'application/json','X-Request-Id':manifest['id']+'-K6-'+str(index)}"
    old_write="with path.open('xb') as stream:stream.write(raw)"
    new_write="with path.open('xb') as stream:\n                __import__('os').fchmod(stream.fileno(),0o600);stream.write(raw)"
    seams=((old_guard,replacement),(before,after),(old_digest,new_digest),(old_header,new_header),(old_write,new_write))
    changed=original
    for old,new in seams:require(changed.count(old)==1,'One exact deferred native observation seam');changed=changed.replace(old,new)
    inverse=changed
    for old,new in reversed(seams):inverse=inverse.replace(new,old)
    require(inverse==original,'Whole original caller inverse except explicit deferred evidence and request transport identity')
    module=ModuleType('_M2_deferred_original_caller');module.__file__=str(CALLER)
    exec(compile(changed,str(CALLER)+':deferred_native_M2','exec'),vars(module));module._original_source=original;module._compiled_source=changed
    return module

def postcheck(manifest,owner,witness,result,out):
    """Exact native rendered/request/seed/token/q/finish closure; no payload scans."""
    legacy=load(PROTOCOL,PROTOCOL_SHA);caller=deferred_caller();bodies=caller.bodies(frozen(caller.OPERANDS,caller.OPERANDS_SHA))
    records=[];read_bytes=0
    for path in sorted((out/'capture').glob('*.json')):
        require(len(records)<8192 and path.resolve()==path and 0<path.stat().st_size<=65536,'Bounded native receipt count/metadata')
        raw=content_read(path);read_bytes+=len(raw);require(read_bytes<=2**25,'Native receipt metadata32MiB');value=json.loads(raw)
        require(type(value)is dict,'Native receipt metadata object');records.append((path,raw,value))
    sys.path.insert(0,str(ADAPTERS));tap=load(TAP,TAP_SHA);joined=[];pairs={};all_ids=[]
    for index,row in enumerate(result['rows']):
        require(row['status']=='HTTP_completed_unqualified' and row['POST_attempts']==1,'Both original requests completed exactly once')
        response_raw=content_read(Path(row['response']['path']),cap=2**21);require(digest(response_raw)==row['response']['sha256'],'Exact completed response digest')
        response=json.loads(response_raw);external='chatcmpl-'+manifest['id']+'-K6-'+str(index)
        require(response['id']==row['external_request_id']==external,'Exact native external transport identity')
        terminals=[v for _,_,v in records if v.get('kind')=='native_terminal' and v.get('request_id')==external]
        require(len(terminals)==1,'One completed native terminal per original body');terminal=terminals[0];native_id=terminal['native_request_id'];all_ids.append(native_id)
        steps=[v for _,_,v in records if v.get('kind')=='worker_step' and v.get('native_request_id')==native_id];steps.sort(key=lambda s:s['position'])
        require(terminal['pid']==owner['main_pid'],'Native HTTP output processor belongs to current API owner')
        require(steps and all(s['pid']==witness['pid'] and s['native_M2_seed']==2026092900+index and s['native_batch_rows'] in (1,2) for s in steps),'Current native worker PID/per-request seed and row count')
        require([s['position'] for s in steps]==list(range(len(steps))),'Every original committed token in order')
        for s in steps:pairs.setdefault((s['pid'],s['native_M2_sampler_step']),[]).append((s['row'],native_id))
        request_path=out/'resident'/('request-pp0-'+str(witness['pid'])+'-'+digest(native_id.encode())+'.json');request_raw=content_read(request_path)
        protocol=legacy.native_request_join(manifest,dict(root_request_id=manifest['id']+'-K6-'+str(index)),witness,request_path,request_raw)
        request=json.loads(request_raw)
        require(request['prompt_sha256']==row['native_prompt_ids_sha256'] and request['prompt_token_count']==row['native_prompt_token_count'],'Actual native registration/rendered response equality')
        post_path=out/'resident'/('post-request-pp0-'+str(witness['pid'])+'-'+digest(native_id.encode())+'.json');post_raw=content_read(post_path);post=json.loads(post_raw)
        require(post['event']=='selected_base_unchanged_after_native_finish' and post['native_request_id']==native_id and post['request_receipt_sha256']==digest(request_raw) and post['resident_receipt_sha256']==protocol['resident_receipt']['sha256'] and post['pid']==witness['pid'] and post['invocation_id']==owner['invocation_id'] and post['boot_id']==request['boot_id'] and post['policy_version']=='base' and post['loaded_lora_adapter_ids']==[],'Original successful native finish/resident/owner/source joins')
        binding=tap.bind_captured_completion(steps=steps,terminal=terminal,request_body=json.loads(bodies[index]),response=response,http_status=200)
        joined.append(dict(index=index,seed=2026092900+index,native_protocol=protocol,native_token_density_binding=binding,successful_resident_finish=dict(path=str(post_path),bytes=len(post_raw),sha256=digest(post_raw))))
    require(len(set(all_ids))==2 and set(v['native_request_id'] for _,_,v in records if v.get('kind')=='native_terminal')==set(all_ids),'No foreign actor terminal in original first-two cohort')
    imports_path=out/'native-M2'/('private-imports-'+str(witness['pid'])+'.json');imports=json.loads(content_read(imports_path))
    require(imports['schema']=='grpo31_native_M2_private_helper_provenance_v1' and imports['pid']==witness['pid'] and imports['invocation_id']==owner['invocation_id'] and imports['source']==helper_provenance() and imports['manifest_sha256']==digest(content_read(out/'manifest.json',cap=2**20)),'Current native worker private helper compiled source and manifest binding')
    cache_path=out/'native-M2'/'initialized-cache.json';cache=json.loads(content_read(cache_path))
    require(cache['schema']=='grpo31_native_M2_actual_initialized_cache_metadata_v1' and cache['pid']==witness['pid'] and cache['invocation_id']==owner['invocation_id'] and cache['max_num_seqs']==2 and cache['KV_pool_bytes']==4831838208 and cache['max_model_len']==32768 and sum(cache['allocated_KV_tensor_bytes'])<=4831838208,'Actual initialized native cache/current owner/config closure')
    concurrent=any(sorted(values)==[(0,all_ids[0]),(1,all_ids[1])] or sorted(values)==[(0,all_ids[1]),(1,all_ids[0])] for values in pairs.values())
    return dict(schema='grpo31_original_K6_native_M2_two_request_native_metadata_closure_v1',native_render_request_seed_token_density_finished=True,concurrent_two_committed_rows_observed=concurrent,requests=joined,actual_cache_metadata=cache,read_metadata_bytes=read_bytes,actual_fit_qualified=False,batched_numerical_qualified=False,actor_gain_qualified=False,whole_GRPO_cycle_qualified=False)

def request_and_capture(assembly,ops,owner,witness,witness_ref,manifest,out,*,owner_gate,ready_deadline):
    row,ref=admission(assembly,manifest);ready=support().wait_HTTP_ready(manifest,owner,owner_gate,ready_deadline)
    caller=deferred_caller();path=out/'manifest.json';raw=content_read(path,cap=2**20);manifest_ref=dict(path=str(path),bytes=len(raw),sha256=digest(raw))
    result=caller.run_pair(manifest,manifest_ref,owner,None,None,owner_gate=owner_gate,output=out/'native-M2-first-two')
    closure=postcheck(manifest,owner,witness,result,out)
    record=dict(schema='grpo31_original_K6_native_M2_owned_first_two_result_v1',runtime_admission=ref,startup_witness=witness_ref,HTTP_readiness=ready,HTTP_pair=result,native_metadata_closure=closure,diagnostic_instrumentation_timings_incomparable=True,whole_GRPO_cycle_qualified=False,actor_gain_qualified=False)
    fd=os.open(out/'native-M2'/'native-closure.json',os.O_CREAT|os.O_EXCL|os.O_WRONLY|os.O_NOFOLLOW,0o600)
    with os.fdopen(fd,'w') as stream:json.dump(record,stream,sort_keys=True,indent=2);stream.write('\n');stream.flush();os.fsync(stream.fileno())
    return record

if __name__=='__main__':print('DEFAULT_OFF_NATIVE_M2_RUNTIME_ROOT_AUTHORITY_REQUIRED')
