"""Independent bounded closed-job metadata closure; no actor or tensor execution."""
import ast
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import resource
import signal
import sys
import time

ROOT=Path('/home/kd/Desktop/proj/gemma_swe')
H=ROOT/'benchmarks/training_perf/research'
P='grpo31-native-M2-cache-actual-readout-resume-20261011-'
LABEL='grpo31_original_K6_first_two_native_M2_cache_metadata_recovery_resume_20261011_gpu0_v1'
JOB=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/LABEL
OUT=ROOT/'grpo_workstation_lab/experiments/RESUMHEADPP1M2CACHE11A'
cache={};refs={};budget=0

def require(ok,message):
    if not ok:raise ValueError(message)

def sha(raw):return hashlib.sha256(raw).hexdigest()

def read(path,cap=2**21):
    global budget
    path=Path(path)
    require(path.is_absolute() and path.resolve()==path and not path.is_symlink(),'Canonical metadata/source path')
    require(not path.is_relative_to(ROOT/'models') and not any(v in path.parts for v in ('code_snapshot','archives','cache'))
        and path.suffix not in ('.so','.safetensors','.bin','.pt','.gz'), 'No model/library/tensor/archive payload')
    if path in cache:return cache[path]
    before=path.stat();require(0<=before.st_size<=cap and budget+before.st_size<=32*2**20,'Pre-read bounded metadata/source')
    raw=path.read_bytes();after=path.stat()
    require((before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns,before.st_ctime_ns)==
            (after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns,after.st_ctime_ns) and len(raw)==before.st_size,'Stable content identity')
    budget+=len(raw);cache[path]=raw;refs[str(path)]=dict(path=str(path),bytes=len(raw),sha256=sha(raw))
    return raw

def record(path):
    value=json.loads(read(path));require(type(value)is dict,'Metadata record object');return value

def pinned(ref):
    raw=read(ref['path']);require(ref==refs[ref['path']],'Exact completed metadata reference');return json.loads(raw)

def load(path):
    spec=importlib.util.spec_from_file_location('independent_'+Path(path).stem,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

def write(name,row):
    path=H/(P+name);raw=(json.dumps(row,indent=2,allow_nan=False)+'\n').encode()
    with path.open('xb') as stream:stream.write(raw)
    path.chmod(0o444);return dict(path=str(path),bytes=len(raw),sha256=sha(raw))

def main():
    require(os.sched_getaffinity(0)=={43} and os.environ['CUDA_VISIBLE_DEVICES']=='','CPU43 empty-CUDA source lane')
    require(all(os.environ[k]=='1' for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS')),'One math thread')
    resource.setrlimit(resource.RLIMIT_AS,(2**30,2**30));signal.alarm(120);started=time.monotonic()
    # Cite only our immutable snapshot of the mutable queue; other new jobs may run.
    mutable=ROOT/'benchmarks/results/training_perf/gpu_queue/status.json'
    snapshot_path=H/(P+'queue-status-snapshot-v1.json')
    if snapshot_path.exists():
        record(snapshot_path);snapshot=refs[str(snapshot_path)]
    else:
        snapshot=write('queue-status-snapshot-v1.json',dict(schema='independent_mutable_queue_status_snapshot_v1',
            captured_utc=datetime.now(timezone.utc).isoformat(),source_path=str(mutable),status=record(mutable),
            scope='Context only; this closure neither assumes nor requires all six GPUs idle.'))
    gates={};C0=record(JOB/'receipt.json');job=record(JOB/'job.json');launch=record(JOB/'launch.json');read(JOB/'log.txt')
    require(C0['label']==job['label']==LABEL and C0['exit_code']==0 and C0['reason']=='completed'
        and C0['timed_out'] is False and C0['command']==job['command']==launch['command'] and C0['gpus']==job['gpus']==launch['gpus']==[0], 'Successful exact closed diagnostic C0')
    require(launch['job_sha256']==sha(cache[JOB/'job.json']) and launch['source_sha256']==job['source_sha256'],'Exact launch/source manifest')
    gates['closed_C0_command_and_source_map']=True
    parent=record(OUT/'startup-parent-result-v1.json');manifest=pinned(parent['manifest']);witness=pinned(parent['startup_witness'])
    owner=record(OUT/'startup-parent-owned-v1.json');cleanup=record(OUT/'parent_dispatch_failure_cleanup_v1.json')
    require(parent['owner']==owner==cleanup['owner'] and parent['startup_witness_earned'] is True
        and parent['actual_GPU_UUID_owner_join_verified'] is True and parent['HTTP_ready_tested'] is True
        and parent['terminal_cleanup_verified'] is True and parent['lab_lease_reconciled'] is True
        and cleanup['lease_reconciled'] is True and cleanup['terminal']==dict(unit=owner['unit'],main_pid=0,invocation_id='',state='inactive'), 'Exact API owner and recorded terminal cleanup')
    require(manifest['id']==OUT.name and manifest['unit']==owner['unit'] and manifest['resource_request']['artifact_root']==str(OUT)
        and manifest['resource_request']['physical_gpu_indices']==[0]
        and manifest['resource_request']['gpu_uuids']==launch['uuids']==['GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4']
        and witness['boot_id']==launch['boot_id'] and witness['invocation_id']==owner['invocation_id']
        and witness['cgroup']=='0::'+owner['control_group']+'\n' and witness['pid']!=owner['main_pid'], 'Startup/native-worker API-owner UUID/boot/cgroup roles')
    require(witness['private_startup_binding']['manifest_sha256']==sha(cache[OUT/'manifest.json'])
        and witness['private_startup_binding']['original_actor_argv']==manifest['actor_argv'],'Native startup source/argv binding')
    permit=pinned(parent['root_permit']);require(parent['root_permit']['sha256']==job['command'][-1],'Root permit literal command pin')
    native=record(OUT/'native-M2/native-closure.json');pair=record(OUT/'native-M2-first-two/result.json')
    require(parent['request_capture']==native and native['HTTP_pair']==pair and native['startup_witness']==parent['startup_witness']
        and native['HTTP_readiness']['ready'] is True and native['HTTP_readiness']['owner_identity']==pair['owner_identity']
        and pair['owner_identity']=={k:owner[k] for k in ('unit','main_pid','main_start_ticks','invocation_id','control_group')},'Ready/original once-only pair/native closure')
    gates['owned_startup_HTTP_UUID_and_terminal_metadata']=True
    # Freshly hash every permitted published source. Original small model config/template pins stay retained-only.
    retained_only=[];fresh={}
    published_job_sources={str(Path(name).relative_to(ROOT)):digest for name,digest in job['source_sha256'].items()}
    require(len(published_job_sources)==len(job['source_sha256']),'No normalized source-path aliases')
    for name,digest in manifest['source_sha256'].items():
        path=ROOT/name
        require(published_job_sources.get(name)==digest,'Current parent source map exactly published in job')
        if path.is_relative_to(ROOT/'models'):retained_only.append(name);continue
        require(sha(read(path))==digest,'Exact current published source');fresh[name]=digest
    require(manifest['source_sha256']==published_job_sources,'Exact entire published458-source map after absolute-to-ROOT normalization')
    gates['published_registry_agreement_and_permitted_current_hashes']=True
    runtime=load(H/'grpo31-native-M2-cache-metadata-recovery-resume-20261011-runtime-v1.py')
    runtime.content_read=lambda path,info=None,cap=65536:read(path,cap)
    # Actual unchanged postcheck runs only retained JSON/source; block model/framework imports.
    require(not any(n=='torch' or n.startswith('torch.') or n=='vllm' or n.startswith('vllm.') for n in sys.modules),'No framework imports')
    reproduced=runtime.postcheck(manifest,owner,witness,pair,OUT)
    require(reproduced==native['native_metadata_closure'],'Exact actual source postcheck closure reproduced')
    gates['actual_frozen_native_protocol_commit_seed_finish_postcheck']=True
    cache_row=record(OUT/'native-M2/initialized-cache.json');context=record(OUT/'native-M2/initialized-cache-guard-context-v1.json')
    require(cache_row==reproduced['actual_cache_metadata'] and cache_row['first_failed_predicate'] is None and all(cache_row['predicates'].values())
        and cache_row['num_blocks']==1843 and cache_row['KV_pool_bytes']==4831838208
        and cache_row['shared_backing_allocation_bytes']==4831313920
        and cache_row['descriptor_sizes']==[4831313920]*6
        and all(d['offset']==0 and d['host_resident'] is False for d in cache_row['descriptors'])
        and cache_row['actual_config']==dict(max_num_seqs=2,max_num_batched_tokens=1024,async_scheduling=False,max_model_len=32768,kv_cache_memory_bytes=4831838208)
        and context['shared_backing_allocation_bytes']==cache_row['shared_backing_allocation_bytes'],'Shared native KV metadata/unchanged pool')
    allocator=read(ROOT/'benchmarks/.venv/lib/python3.12/site-packages/vllm/v1/worker/utils.py').decode()
    function=next(n for n in ast.parse(allocator).body if isinstance(n,ast.FunctionDef) and n.name=='allocate_kv_cache')
    body=ast.get_source_segment(allocator,function)
    require(body.count('buf = torch.zeros(')==1 and 'raw_size = sizes.pop()' in body and 'kv_caches.update((name, buf)' in body,'Installed single backing allocator source')
    require(set(n for g in cache_row['groups'] for n in g['layer_names'])=={f'language_model.model.layers.{i}.self_attn.attn' for i in range(60)},'All60 native grouped KV views')
    gates['source_derived_one_shared_KV_backing_not_descriptor_sum']=True
    records=[(Path(path),json.loads(raw)) for path,raw in cache.items() if path.parent==OUT/'capture']
    kinds=Counter(row.get('kind') for _,row in records);require(kinds['worker_step']==kinds['actual_committed_independent_current_head']==kinds['independently_recomputed_native_current_head']==511 and kinds['native_terminal']==2,'Complete bounded token/current-head/terminal receipts')
    pairs=defaultdict(list);summaries=[]
    for index,request in enumerate(reproduced['requests']):
        row=pair['rows'][index];binding=request['native_token_density_binding'];native_id=request['native_protocol']['internal_request_id']
        steps=sorted([v for _,v in records if v.get('kind')=='worker_step' and v['native_request_id']==native_id],key=lambda x:x['position'])
        heads={v['position']:(p,v) for p,v in records if v.get('kind')=='actual_committed_independent_current_head' and v['native_request_id']==native_id}
        raw_heads={v['position']:(p,v) for p,v in records if v.get('kind')=='independently_recomputed_native_current_head' and v['native_request_id']==native_id}
        require(len(steps)==len(heads)==len(raw_heads)==row['completion_tokens']==[281,230][index]
            and sorted(heads)==sorted(raw_heads)==list(range(len(steps))) and row['POST_attempts']==1
            and row['seed']==2026092900+index and row['native_prompt_token_count']==2626
            and len(binding['generated_token_ids'])==len(steps),'Every original request/token ordinal once')
        for step in steps:
            position=step['position'];hp,head=heads[position];rp,raw=raw_heads[position]
            require(step['sampled_token_id']==binding['generated_token_ids'][position]==head['selected_token_id']==raw['selected_token_id']
                and head['pid']==raw['pid']==step['pid']==witness['pid']
                and head['invocation_id']==raw['invocation_id']==owner['invocation_id']
                and head['actor_manifest_sha256']==raw['actor_manifest_sha256']==sha(cache[OUT/'manifest.json'])
                and head['prompt_sha256']==raw['prompt_sha256']==row['native_prompt_ids_sha256']
                and head['prompt_token_count']==raw['prompt_token_count']==2626
                and head['prediction_position']==raw['prediction_position']==2625+position
                and head['raw_current_receipt']==rp.name and head['raw_current_receipt_sha256']==sha(cache[rp]), 'Current-head raw/committed native ownership/token/source joins')
            require(head['current_native_logprob']==raw['current_native_logprob'] and math.isfinite(head['current_native_logprob'])
                and head['raw_logits_sha256_before']==head['raw_logits_sha256_after']==raw['raw_logits_sha256_before']==raw['raw_logits_sha256_after']
                and all(head[k] is False and raw[k] is False for k in ('HTTP_behavior_read_as_current','forced_sampling_logprobs_used_as_current','sampler_logprobs_read_as_current','trace_replay_enabled'))
                and head['raw_logits_bytes_unchanged'] is raw['raw_logits_bytes_unchanged'] is True
                and head['raw_logits_shape']==raw['raw_logits_shape']==[262144]
                and head['policy_version']==raw['policy_version']=='base','Independent selected current-q metadata; no sampling score substitution')
            require(step['raw_model_logprob']==step['sampling_logprob'] and math.isfinite(step['raw_model_logprob'])
                and step['native_M2_seed']==2026092900+index and step['requested']==dict(temperature=1.0,top_p=1.0,top_k=0,min_p=0.0,presence_penalty=0.0,frequency_penalty=0.0,repetition_penalty=1.0)
                and step['effective']==dict(temperature=1.0,top_p=1.0,top_k=262144,min_p=0.0),'Exact original neutral per-request RNG/density controls')
            pairs[step['native_M2_sampler_step']].append((step['row'],native_id,step['native_M2_slot']))
        summaries.append(dict(index=index,seed=row['seed'],POST_attempts=1,completion_tokens=len(steps),prompt_tokens=2626,
            external_request_id=row['external_request_id'],native_request_id=native_id,body_sha256=row['request_body_sha256'],
            response=row['response'],all_native_ordinals_unique=True,all_current_q_raw_receipts_joined=True,finish_reason=binding['finish_reason']))
    concurrent=[key for key,values in pairs.items() if len(values)==2 and len({v[0] for v in values})==len({v[1] for v in values})==len({v[2] for v in values})==2]
    require(concurrent and reproduced['concurrent_two_committed_rows_observed'] is True,'Actual two distinct concurrently committed native rows/slots')
    gates['all511_unique_native_RNG_token_and_independent_selected_q_joins']=True
    gates['actual_two_committed_native_rows_same_sampler_steps']=True
    old_processes=[]
    for pid,ticks in ((owner['main_pid'],owner['main_start_ticks']),(witness['pid'],witness['start_ticks']),(launch['pid'],None)):
        path=Path('/proc')/str(pid)/'stat';same=None
        if not path.exists():state='absent'
        else:
            fields=path.read_text().split(') ',1)[1].split();observed=int(fields[19]);same=observed==ticks if ticks is not None else None;state='PID_reused' if same is False else 'present_identity_unresolved'
        require(state!='present_identity_unresolved','Old owned process has not survived closed C0')
        old_processes.append(dict(pid=pid,expected_start_ticks=ticks,state=state))
    gates['recorded_cleanup_and_old_owner_processes_absent_or_reused']=True
    require(not any(n=='torch' or n.startswith('torch.') or n=='vllm' or n.startswith('vllm.') for n in sys.modules),'No framework imports')
    input_digest=sha(json.dumps(refs,sort_keys=True,separators=(',',':')).encode())
    result=dict(schema='grpo31_native_M2_independent_actual_metadata_closure_v1',passed=all(gates.values()),gates=gates,
        created_utc=datetime.now(timezone.utc).isoformat(),job_label=LABEL,experiment_id=OUT.name,C0=refs[str(JOB/'receipt.json')],
        manifest=parent['manifest'],startup_witness=parent['startup_witness'],parent=refs[str(OUT/'startup-parent-result-v1.json')],
        cleanup=refs[str(OUT/'parent_dispatch_failure_cleanup_v1.json')],producer_native_closure=refs[str(OUT/'native-M2/native-closure.json')],
        queue_context_snapshot=snapshot,queue_context_does_not_assert_all6_free=True,
        source_scope=dict(published_sources=len(manifest['source_sha256']),fresh_current_sources_hashed=len(fresh),retained_only_unread_model_config_template_paths=retained_only,
            published_maps_exactly_equal=True,full_model_header_DSO_or_weight_equivalence_earned=False),
        requests=summaries,total_committed_tokens=511,concurrent_two_committed_sampler_steps=len(concurrent),
        shared_KV_backing_bytes=4831313920,KV_pool_bytes=4831838208,KV_descriptor_sum_bytes=28987883520,KV_descriptor_sum_is_not_allocation=True,
        num_blocks=1843,actual_short_two_request_execution_completed=True,full32k_M2_fit=False,actual_free_pool_blocks=None,peak_graph_workspace_bytes=None,
        host_pair_seconds=pair['host_cohort_makespan_seconds'],outer_C0_seconds=C0['wall_seconds'],parent_seconds=parent['wall_seconds'],
        timing_scope='Instrumented first two requests only; no matched serial control, performance gain, energy or whole-cycle denominator.',
        old_owned_processes=old_processes,read_metadata_and_source_bytes=budget,input_file_count=len(refs),input_pins_digest=input_digest,
        input_pins=refs,framework_GPU_calls=0,tensor_model_header_DSO_archive_trace_bytes_read=0,
        qualification=dict(numerical=False,training_quality=False,policy_density=False,whole_GRPO_cycle=False,actor_gain=False,performance_best=False,MFU=False,bandwidth=False,energy=False),
        scope_limitations=['Raw logits unchanged/current-q arithmetic are source/producer metadata witnesses; no logits/tensors independently reread.',
            'Original full K6 learner/reward/objective cycle remains unexecuted by this first-two cohort.',
            'Three original model small config/template source pins are retained only; no model path was read.'],
        elapsed_seconds=time.monotonic()-started,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    pin=write('result-v1.json',result);print(json.dumps(dict(passed=result['passed'],gates=len(gates),bytes_read=budget,result=pin)))
    signal.alarm(0)

if __name__=='__main__':main()
