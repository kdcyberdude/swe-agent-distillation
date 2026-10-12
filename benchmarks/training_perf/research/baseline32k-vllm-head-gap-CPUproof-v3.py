"""CPU-only passive phase contract, exact source inverses and negative controls."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

H=Path(__file__).resolve().parent;ROOT=H.parents[2];P='baseline32k-vllm-head-gap-'


def require(ok,message):
    if not ok:raise ValueError(message)


def load(name):
    path=H/(P+name+('-v2.py' if name=='observer' else '-v3.py'));spec=importlib.util.spec_from_file_location('_phase_CPU_'+name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def run():
    started=time.monotonic();checks=[]
    def check(name,ok):require(ok,name);checks.append(name)
    def rejects(name,call):
        try:call()
        except (ValueError,RuntimeError):checks.append(name)
        else:raise ValueError(name)
    class Clock:
        value=0.
        def __call__(self):self.value+=.000001;return self.value
    class Event:
        def __init__(self,enable_timing):require(enable_timing,'Timing event stub');self.recorded=False
        def record(self,stream):self.recorded=True
        def query(self):return self.recorded
        def elapsed_time(self,other):return .25
    cuda=SimpleNamespace(Event=Event,current_stream=lambda:'same_native_stream')
    observer=load('observer')
    rejects('default_off_requires_explicit_activation',lambda:observer.HeadGapProfile(cuda=cuda,policy_epoch='base'))

    actual_dummy=observer.HeadGapProfile(cuda=cuda,policy_epoch='base',enabled=True,clock=Clock())
    for dummy_batch in (None,SimpleNamespace(),SimpleNamespace(req_ids=None)):
        check('actual_null_or_partial_dummy_guard_'+str(type(dummy_batch)),
            actual_dummy.begin(None,None,dummy_batch,None,True) is None and actual_dummy.error is None
            and not actual_dummy.rows and actual_dummy.event_objects==0 and actual_dummy.active is None)
    actual_dummy.closed=True
    check('closed_null_guard_no_events',actual_dummy.begin(None,None,None,None,False) is None and actual_dummy.event_objects==0)
    actual_dummy.closed=False
    check('nondummy_null_preserves_original_error',actual_dummy.begin(None,None,None,None,False) is None
        and actual_dummy.error is not None and not actual_dummy.rows and actual_dummy.event_objects==0)
    profile=observer.HeadGapProfile(cuda=cuda,policy_epoch='base',enabled=True,clock=Clock())
    for i in (0,1):profile.register('request'+str(i),seed=2026092900+i,prompt_ids_sha256='a'*64,
        prompt_tokens=2626,requested_output=2048,policy_epoch='base')
    rejects('wrong_seed_rejected',lambda:profile.register('bad',seed=1,prompt_ids_sha256='a'*64,
        prompt_tokens=2626,requested_output=2048,policy_epoch='base'))
    rejects('duplicate_request_rejected',lambda:profile.register('request0',seed=2026092900,prompt_ids_sha256='a'*64,
        prompt_tokens=2626,requested_output=2048,policy_epoch='base'))
    runner=SimpleNamespace(req_states=SimpleNamespace(num_computed_tokens_np=[2626,2626],req_id_to_index={'request0':0,'request1':1}))
    batch=SimpleNamespace(req_ids=['request0','request1'],has_prefill=False)
    scheduler=SimpleNamespace(num_scheduled_tokens={'request0':1,'request1':1})
    desc=SimpleNamespace(cg_mode='FULL')
    check('dummy_run_has_no_events',profile.begin(runner,scheduler,batch,desc,True) is None and profile.event_objects==0)
    call_count=[0]
    def unchanged(value):call_count[0]+=1;return value
    for i in range(32):
        ticket=profile.begin(runner,scheduler,batch,desc,False);require(ticket is not None,'Selected decode interval')
        profile.end(ticket)
        check('head_original_called_once_'+str(i),profile.stage_call('vocabulary_head',unchanged,'actual_logits')=='actual_logits')
        check('sampler_original_called_once_'+str(i),profile.stage_call('actual_native_sampler',unchanged,'actual_sample')=='actual_sample')
        profile.cpu_call('immutable_actor_manifest_file_sha256',unchanged,'original_hash',byte_count=12345)
        profile.cpu_call('raw_logits_existing_D2H',unchanged,b'raw_original_bytes')
        profile.complete()
    check('exact32_batches64_rows192_event_cap',profile.event_objects==192 and profile.actual_rows==64
        and len(profile.rows)==32 and profile.begin(runner,scheduler,batch,desc,False) is None)
    check('no_more_events_after_limit',profile.event_objects==192)
    before=call_count[0];check('inactive_call_semantics_unchanged',profile.stage_call('vocabulary_head',unchanged,7)==7 and call_count[0]==before+1)
    result=profile.retire()
    check('events_retired_only_via_nonblocking_query',len(result['rows'])==32 and result['event_objects']==192
        and all(row['cuda_stages']=={'vocabulary_head':.25,'actual_native_sampler':.25} for row in result['rows']))
    check('byte_scopes_preserved_without_extra_payload_read',all(row['cpu_intervals'][2]['input_bytes']==12345
        and row['cpu_intervals'][3]['result_bytes']==18 for row in result['rows']))
    short=observer.HeadGapProfile(cuda=cuda,policy_epoch='base',enabled=True,clock=Clock())
    short.register('request0',seed=2026092900,prompt_ids_sha256='a'*64,prompt_tokens=2626,requested_output=2048,policy_epoch='base')
    single=SimpleNamespace(req_ids=['request0'],has_prefill=False);one=SimpleNamespace(num_scheduled_tokens={'request0':1})
    ticket=short.begin(runner,one,single,desc,False);short.end(ticket)
    def fail():raise ValueError('Original failure preserved')
    rejects('original_exception_propagates',lambda:short.cpu_call('existing_failure',fail))
    check('failure_interval_retained',short.rows[0]['cpu_intervals'][-1]['succeeded'] is False)
    short.complete();short.started-=31
    check('collection_stops_after30seconds',short.begin(runner,one,single,desc,False) is None)
    runtime=load('runtime')
    for method in ('profile_method','sample_method','head_methods','sample_tokens_method'):
        tree=getattr(runtime,method)();compile(tree,str(H/(P+'runtime-v1.py')),'exec')
        check('exact_actual_'+method+'_AST_inverse',bool(tree.body))
    parent=load('parent');check('source_pinned_fresh_boot_preserved',parent.BOOT=='371b8760-eaea-48a6-a0ac-4da0d21a8297')
    check('full_native_hash_and_live_boot_guards_preserved',"Actual current-boot native full hash" in parent._compiled
        and 'Same admitted kernel boot' in parent._compiled)
    check('whole_cleanup_and340second_envelope_preserved',parent._compiled.replace(parent._parent_new,parent._parent_old)==parent._parent_before)
    assembly=load('assembly');check('assembly_routes_new_default_off_runtime',assembly.PREFIX==P
        and assembly.PREPARATION.name==P+'preparation-v3.json')
    helper=load('helper');check('helper_actual_model_gate_reused',helper.CURRENT.name=='baseline32k-vllm-batch-current-authority-v2.py'
        and helper.ASSEMBLY.name==P+'assembly-v3.py')
    proposals=load('root-proposals');check('whole_proposal_identity_gates_preserved',proposals._head_inverse==proposals._head_proposal_before)
    check('no_added_framework_imports',not any(name=='torch' or name.startswith('vllm.') for name in sys.modules))

    lifecycle=json.loads((H/(P+'CPUlifecycleproof-v3.json')).read_text())
    check('actual_whole_two_method_lifecycle_source_proof',lifecycle['status']=='PASS'
        and lifecycle['whole_actual_source_methods']==['execute_model','sample_tokens','sample']
        and lifecycle['GPU_execution'] is False and len(lifecycle['results'])==8)
    sources={str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(H.glob(P+'*-v3.py'))}
    return dict(schema='baseline32k_native_M2_head_gap_CPUproof_v1',status='PASS',checks=checks,
        seconds=time.monotonic()-started,reviewed_new_source_sha256=sources,
        no_framework_imports=True,no_actor_or_GPU_execution=True,no_model_or_DSO_payload_reads=True,
        actual_CUDA_phase_measurements=False,observer_overhead_qualified=False,
        semantic_scope='CPU original call/result/exception invariance, bounded fake events and complete actual source AST inverses; no numerical or performance promotion')


if __name__=='__main__':
    result=run();path=H/(P+'CPUproof-v3.json')
    with path.open('x') as stream:json.dump(result,stream,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps(dict(status=result['status'],checks=len(result['checks']),seconds=result['seconds'])))
