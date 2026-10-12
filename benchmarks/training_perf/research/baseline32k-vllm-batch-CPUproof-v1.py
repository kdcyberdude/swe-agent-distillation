"""Stdlib semantic/source proof of the default-off original-M2 batch successor."""
import argparse
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time
from types import ModuleType, SimpleNamespace as NS

ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
PREFIX='baseline32k-vllm-batch-'
checks=[]


def check(name,value):
    assert value,name
    checks.append(name)


def ref(path):
    raw=path.read_bytes()
    return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def write(path,value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    return ref(path)


def load(name):
    path=HERE/(PREFIX+name)
    spec=importlib.util.spec_from_file_location('_batch_'+name,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prove():
    started=time.monotonic()
    os.sched_setaffinity(0,{44})
    resource.setrlimit(resource.RLIMIT_AS,(2*2**30,2*2**30))
    signal.alarm(120)
    runtime=load('runtime-v1.py')
    assembly=load('assembly-v1.py')
    parent=load('parent-v1.py')
    profile=load('profile-v1.py')
    method=runtime.profile_method()
    check('actual_staged_method_exact_inverse',len(method.body)==1)
    check('original_inference_mode_decorator',ast.unparse(method.body[0].decorator_list[0])=='torch.inference_mode()')
    check('parent190s_readiness240s_actor330s_outer',all(s in parent._compiled for s in
        ['started + 190','ready_deadline=started+190',"req['timeout_seconds'] == 240",'330-(time.monotonic()-started)']))
    check('original_cleanup_function_retained','cleanup_function(lease, own, ops)(owner, out)' in parent._compiled)
    check('explicit_disk_floor8_quota1',"req['disk_free_min_gib'] == 8" in parent._compiled and "req['disk_output_quota_gib'] == 1" in parent._compiled)
    check('runtime_original_callback_order',all(s in (HERE/(PREFIX+'runtime-v1.py')).read_text() for s in
        ['result=original_register(runner,req)','result=original_finish(runner,native_request_id)','_prior_request_capture(*args,**kwargs)']))
    saved_builder=assembly._profile_old_build
    assembly._profile_old_build=lambda *args:dict(resource_request={})
    generated=assembly.build(None,None)
    assembly._profile_old_build=saved_builder
    check('actual_builder_has240s_and8plus1GiB_disk_envelope',generated['resource_request']==dict(
        timeout_seconds=240,disk_free_min_gib=8,disk_output_quota_gib=1))

    class Event:
        tick=0
        complete=True
        def __init__(self,enable_timing):
            assert enable_timing
            self.when=None
        def record(self,stream):
            assert stream is fake_stream
            self.when=Event.tick
            Event.tick+=.2
        def query(self):
            return self.complete
        def elapsed_time(self,other):
            return other.when-self.when
    fake_stream=object()
    cuda=NS(Event=Event,current_stream=lambda:fake_stream)
    observer=profile.DecodeProfile(cuda=cuda,policy_epoch='base',enabled=True,clock=lambda:1.0)
    for i in range(2):
        observer.register('r'+str(i),seed=2026092900+i,prompt_ids_sha256='a'*64,
            prompt_tokens=2626,requested_output=2048,policy_epoch='base')
    runner=NS(req_states=NS(req_id_to_index={'r0':0,'r1':1},num_computed_tokens_np=[0,0]))
    batch=NS(req_ids=['r0','r1'],has_prefill=True)
    descriptor=NS(cg_mode='PIECEWISE')
    check('dummy_warmup_emits_no_events',observer.begin(runner,NS(),batch,descriptor,True) is None and not observer.rows)
    ticket=observer.begin(runner,NS(num_scheduled_tokens={'r0':512,'r1':512}),batch,descriptor,False)
    observer.end(ticket)
    check('actual_prefill_classification',observer.rows[-1]['phase']=='prefill' and observer.rows[-1]['actual_prefill_queries']==[512,512])
    runner.req_states.num_computed_tokens_np=[2626,2600]
    ticket=observer.begin(runner,NS(num_scheduled_tokens={'r0':1,'r1':26}),batch,descriptor,False)
    observer.end(ticket)
    check('actual_mixed_classification',observer.rows[-1]['phase']=='mixed' and observer.rows[-1]['actual_decode_queries']==[1,0])
    runner.req_states.num_computed_tokens_np=[2627,2626]
    batch.has_prefill=False
    for _ in range(62):
        ticket=observer.begin(runner,NS(num_scheduled_tokens={'r0':1,'r1':1}),batch,descriptor,False)
        observer.end(ticket)
    check('bounded64steps128events',len(observer.rows)==64 and len(observer.pending)==64)
    check('at_cap_native_extra_step_not_observed',observer.begin(runner,NS(),batch,descriptor,False) is None)
    result=observer.retire()
    check('actual_prefill_and_decode_event_summary',result['phase_cuda_ms']['prefill']['count']==1 and result['phase_cuda_ms']['decode']['count']==62)
    check('four_decode_warmup_rows_excluded_summary',result['steady_decode_cuda_ms']['count']==58)
    check('63_stream_gap_events',len(result['cuda_stream_gaps_ms'])==63 and result['cuda_stream_gap_distribution_ms']['count']==63)
    check('no_timing_qualification_fabricated',result['event_overhead_qualified'] is False and result['timing_comparisons_held'] is True)
    check('prefill_scope_included_honestly','prefill' not in result['excludes'])
    check('unknown_hardware_metrics',all(result[k] is None for k in ('board_energy','useful_MFU','DRAM_bandwidth','PCIe_bandwidth')))
    bad=profile.DecodeProfile(cuda=cuda,policy_epoch='base',enabled=True)
    bad.register('r0',seed=2026092900,prompt_ids_sha256='a'*64,prompt_tokens=2626,requested_output=2048,policy_epoch='base')
    runner.req_states.num_computed_tokens_np=[32768,2626]
    check('combined_cap_violation_fails_observer',bad.begin(runner,NS(num_scheduled_tokens={'r0':1}),NS(req_ids=['r0']),descriptor,False) is None and bad.error is not None)
    unfinished=profile.DecodeProfile(cuda=cuda,policy_epoch='base',enabled=True)
    unfinished.register('r0',seed=2026092900,prompt_ids_sha256='a'*64,prompt_tokens=2626,requested_output=2048,policy_epoch='base')
    runner.req_states.num_computed_tokens_np=[2626,2626]
    ticket=unfinished.begin(runner,NS(num_scheduled_tokens={'r0':1}),NS(req_ids=['r0']),descriptor,False)
    unfinished.end(ticket)
    unfinished.pending[0][1].complete=False
    try:
        unfinished.retire()
        rejected=False
    except RuntimeError:
        rejected=True
    check('incomplete_events_never_synchronized_or_fabricated',rejected)

    native=ModuleType('vllm.v1.worker.gpu.model_runner')
    native.torch=NS(cuda=cuda,inference_mode=lambda:lambda fn:fn)
    for name in ('SchedulerOutput','IntermediateTensors','ModelRunnerOutput'):
        setattr(native,name,type(name,(),{}))
    sys.modules[native.__name__]=native
    actual=NS(lora_manager=NS(list_adapters=lambda:[]),execute_model=lambda *args:'original')
    saved=actual.execute_model
    runtime.attach_profile(actual)
    check('bind_only_owned_runner_instance',actual.execute_model.__self__ is actual and actual._grpo31_profile_original_method is saved)
    check('observer_registered_before_requests',actual._grpo31_decode_profile.requests=={})
    for name in ('update_pp_decode_requests','finish_requests','free_states','add_requests','update_requests'):
        setattr(actual,name,lambda *args:None)
    actual.block_tables=NS(apply_staged_writes=lambda:None)
    actual.kv_connector=NS(no_forward=lambda scheduler:'original_empty_result')
    actual._merge_ec_connector_no_forward=lambda scheduler,result:result
    check('native_empty_dispatch_unchanged',actual.execute_model(NS(total_num_scheduled_tokens=0))=='original_empty_result')
    del sys.modules[native.__name__]
    command_authority=parent.authority()
    manifest=json.loads((ROOT/'grpo_workstation_lab/experiments/RESUMHEADPP1M2CACHE11A/manifest.json').read_text())
    ident='RESUMHEADPP1BATCHCPUPROOF'
    out=ROOT/'grpo_workstation_lab/experiments'/ident
    manifest.update(id=ident,unit='grpo-lab-'+ident.lower()+'.service',command=['/usr/bin/env','--chdir='+str(ROOT),
        str(ROOT/'benchmarks/.venv/bin/python'),str(HERE/(PREFIX+'worker-v1.py')),'--worker','--manifest',str(out/'manifest.json')])
    manifest['resource_request'].update(artifact_root=str(out),timeout_seconds=240,
        host_ram_peak_gib_estimate=49,cpu_threads=2,disk_free_min_gib=8,disk_output_quota_gib=1)
    worker=HERE/(PREFIX+'worker-v1.py')
    manifest['source_sha256'][str(worker.relative_to(ROOT))]=ref(worker)['sha256']
    command=command_authority.owned_startup_command(manifest,[0,1])
    check('actual240s_owned_command_generated_no_launch','--property=RuntimeMaxSec=240' in command)
    check('original90s_cleanup_and_controlgroup_retained','--property=TimeoutStopSec=90' in command and '--property=KillMode=control-group' in command)
    check('hard49GiB_no_swap_actor_bound','--property=MemoryMax='+str(49*2**30) in command and '--property=MemorySwapMax=0' in command)
    check('all6_EX_and_legacy_global_EX_required','isolated_queue_GPU_indices' in (HERE/(PREFIX+'controller-v1.py')).read_text())
    check('no_actual_framework_import',all(name not in sys.modules for name in ('torch','triton','vllm','numpy')))

    names=['profile-v1.py','runtime-v1.py','assembly-v1.py','parent-v1.py','worker-v1.py','site-v1.py','controller-v1.py','prepare-v1.py','CPUproof-v1.py']
    sources={str((HERE/(PREFIX+n)).relative_to(ROOT)):ref(HERE/(PREFIX+n))['sha256'] for n in names}
    row=dict(schema='baseline32k_native_M2_batch_CPUproof_v1',status='PASS',checks=checks,
        reviewed_new_source_sha256=sources,seconds=time.monotonic()-started,
        actual_GPU_or_actor_execution=False,framework_imports=0,authority_issued=False,
        scope='Staged method inverse, exact owned command generation, mocks of64 bounded events/classification and original q/cleanup callback order',
        remaining='Fresh root source/owner/lease/currentboot authority and actual GPU execution; mock timing is not GPU evidence')
    proof=write(HERE/(PREFIX+'CPUproof-v1.json'),row)
    private_path=HERE/(PREFIX+'preparation-v1.json')
    private=json.loads(private_path.read_text())
    private['source_sha256'].update(sources)
    private.update(source_count=len(private['source_sha256']),source_proof_passed=True,source_proof=proof)
    private_ref=write(private_path,private)
    parent_path=HERE/(PREFIX+'parent-preparation-v1.json')
    parent_prep=json.loads(parent_path.read_text())
    parent_prep['source_sha256'].update(sources)
    parent_prep.update(source_count=len(parent_prep['source_sha256']),source_proof_passed=True,
        source_proof=proof,private_assembly_preparation=private_ref)
    parent_ref=write(parent_path,parent_prep)
    helper_path=HERE/(PREFIX+'helper-v1.py')
    helper=load('helper-v1.py')
    text=helper_path.read_text()
    before="bytes="+str(helper.PRIVATE_PREP['bytes'])+",sha256='"+helper.PRIVATE_PREP['sha256']+"'"
    after="bytes="+str(private_ref['bytes'])+",sha256='"+private_ref['sha256']+"'"
    assert text.count(before)==1
    text=text.replace(before,after).replace(helper.PARENT_PREP_SHA,parent_ref['sha256'])
    helper_path.write_text(text)
    dispatch_path=HERE/(PREFIX+'dispatch-preparation-v1.json')
    dispatch=json.loads(dispatch_path.read_text())
    dispatch['source_sha256'].update(sources)
    dispatch['source_sha256'][str(helper_path.relative_to(ROOT))]=ref(helper_path)['sha256']
    dispatch.update(source_count=len(dispatch['source_sha256']),source_proof_passed=True,
        source_proof=proof,private_preparation=private_ref,runtime_parent_preparation=parent_ref,helper=ref(helper_path))
    dispatch_ref=write(dispatch_path,dispatch)
    held_path=HERE/(PREFIX+'manifest-PREP-v1.json')
    held=json.loads(held_path.read_text())
    held.update(private_preparation=private_ref,parent_preparation=parent_ref,dispatch_preparation=dispatch_ref,
        source_proof=proof,helper=ref(helper_path),source_sha256=dispatch['source_sha256'])
    write(held_path,held)
    print(json.dumps(dict(status='PASS',checks=len(checks),seconds=row['seconds'],framework_imports=0,GPU_actions=0)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prove',action='store_true')
    args=parser.parse_args()
    if args.prove:
        prove()
    else:
        print('DEFAULT_OFF_CPU_PROOF')
