"""Exact physical script and inherited protected admission, before model/GPU."""
import ast
import builtins
from copy import deepcopy
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import resource
import sys
import time
from types import FunctionType,SimpleNamespace as NS

HERE=Path(__file__).resolve().parent
PREFIX='sft31-current-combined-route-profile-resume-20261010-'
READY='sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-ready-fix-'


def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def ref(path):
    path=Path(path).resolve();data=path.read_bytes();return dict(path=str(path),bytes=len(data),sha256=hashlib.sha256(data).hexdigest())


def lease_collaborators(namespace,worker,plan,ap_path,sha,read):
    """No queued_leases body is replaced; only future records/process primitives."""
    output=HERE/'NEVER_CREATED_CACHE_MODEL_OUTPUT';outer=HERE/(PREFIX+'NEVER_CREATED_VIRTUAL_JOB')
    command=[str(worker.ROOT/'benchmarks/.venv/bin/torchrun'),'--standalone','--nproc-per-node=6','--',str(worker.ENTRY),'--run','--plan',str(ap_path),'--mode','candidate','--output',str(output)]
    source_registry={**plan['source_sha256'],str(ap_path):sha(ap_path)}
    job=dict(gpus=list(range(6)),source_sha256=source_registry)
    job_sha=hashlib.sha256(json.dumps(job,sort_keys=True).encode()).hexdigest()
    config=dict(mode='candidate',uuids=plan['GPU_UUIDs'],outer_plan_sha256=sha(ap_path),outer_job=str(outer),token='strict-future-config-token')
    launch=dict(command=command,outer_plan_sha256=sha(ap_path),controller_pid=100,pid=102)
    root=dict(job_sha256=job_sha,gpus=list(range(6)),uuids=plan['GPU_UUIDs'],pid=100,source_sha256=source_registry)
    records={str(output/'config.json'):config,str(output/'launch.json'):launch,str(outer/'job.json'):job,str(outer/'launch.json'):root}
    class VirtualPath:
        def __init__(self,path):self.path=str(path)
        def __truediv__(self,name):return VirtualPath(self.path+'/'+str(name))
        def __str__(self):return self.path
        def resolve(self):return self
        def exists(self):return self.path in records
        def read_text(self):
            assert self.path=='/proc/self/stat'
            return '103 (strict descriptor process) S '+' '.join(['0']*18+['77'])
    def path(value):
        value=str(value)
        return VirtualPath(value) if value.startswith((str(output),str(outer))) or value=='/proc/self/stat' else Path(value)
    def read_(value):return deepcopy(records[str(value)]) if str(value) in records else read(value)
    def sha_(value):
        if str(value) in records:return hashlib.sha256(json.dumps(records[str(value)],sort_keys=True).encode()).hexdigest()
        return sha(value)
    writers=[];imports=[];witnesses=[]
    LAB=HERE/(PREFIX+'NEVER_CREATED_VIRTUAL_LAB');UUIDS=plan['GPU_UUIDs']
    wanted={str(LAB/'lease.lock'):'READ',**{str(LAB/'gpu-leases'/f'{uuid}.lock'):'WRITE' for uuid in UUIDS}}
    def ancestor_lock_witness(record,argv,locks):
        assert record==launch and argv==command and locks==wanted and len(locks)==7
        witnesses.append(dict(command_exact=True,all_six_UUIDs_exact=True,seven_canonical_lock_modes_exact=True))
        return dict(passed=True,source_descriptor_only=True,actual_OFD_lease_earned=False)
    def descendant(child,parent):assert (child,parent)==(102,100);return True
    imported=builtins.__import__
    lease_module=load(HERE/'e2b_sft_critical_path_profile_lease_resume_20261008.py','actual_lease_source_only_definitions')
    lease_view=NS(**{**vars(lease_module),'ancestor_lock_witness':ancestor_lock_witness})
    def import_(name,globals=None,locals=None,fromlist=(),level=0):
        if name=='e2b_sft_critical_path_profile_lease_resume_20261008':imports.append(name);return lease_view
        if name=='gpu_queue':imports.append(name);return NS(LAB=LAB,UUIDS=UUIDS)
        if name=='pm_sft_controller_v1':imports.append(name);return NS(descendant=descendant)
        assert not name.startswith(('torch','transformers','triton','numpy','safetensors','pynvml')),name
        return imported(name,globals,locals,fromlist,level)
    os_=NS(environ=dict(LOCAL_RANK='1',RANK='1',CUDA_VISIBLE_DEVICES=','.join(UUIDS),OMP_NUM_THREADS='4'),
        getppid=lambda:100,getpid=lambda:103,getpgrp=lambda:103,sched_getaffinity=lambda pid:set(range(24)))
    namespace.update(Path=path,read=read_,sha=sha_,write=lambda path,value:writers.append((str(path),value)),os=os_,
        ctypes=NS(CDLL=lambda name:NS(prctl=lambda *args:0)))
    builtins.__import__=import_
    return dict(original_import=imported,records=records,source_registry=source_registry,witnesses=witnesses,imports=imports,writers=writers,
        os_view=os_,held_manifest_path=plan['root_binding']['MF_path'],actual_OFD_lease_earned=False,actual_queue_reads=0,actual_process_stat_reads=0)


def queued_controls(worker,prep):
    plan=deepcopy(prep);plan.update(default_off=False,dispatch_allowed=True)
    for key in ('layer_sharded_binding','inner_mlp_replay','centered_attention','fused_attention','two_buffer_prefetch','combined_profile'):
        plan[key].update(root_admitted=True,source_review_passed=True)
    route=worker.build_route(plan,None);function=route.namespace['queued_leases'];output=HERE/'NEVER_CREATED_CACHE_MODEL_OUTPUT'
    ap_path=worker.APS['integration'];ap_sha=hashlib.sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest()
    controls={}
    for kind in ('positive','stale_factory_file','child_argv','child_AP_SHA','config_UUID','config_AP_SHA','outer_GPUs','outer_UUID','outer_source_registry','outer_job_SHA','controller_PID'):
        ns={**function.__globals__,'AP':ap_path,'PREP':worker.PREPS['integration'],'__file__':str(worker.ENTRY)}
        if kind=='stale_factory_file':ns['__file__']=str(worker._v1.READY)
        state=lease_collaborators(ns,worker,plan,ap_path,lambda path:ap_sha,lambda path:(_ for _ in ()).throw(AssertionError(str(path))))
        records=state['records'];outer=HERE/(PREFIX+'NEVER_CREATED_VIRTUAL_JOB')
        if kind=='child_argv':records[str(output/'launch.json')]['command'][4]=str(worker._v1.READY)
        if kind=='child_AP_SHA':records[str(output/'launch.json')]['outer_plan_sha256']='0'*64
        if kind=='config_UUID':records[str(output/'config.json')]['uuids']=list(reversed(plan['GPU_UUIDs']))
        if kind=='config_AP_SHA':records[str(output/'config.json')]['outer_plan_sha256']='0'*64
        if kind=='outer_GPUs':records[str(outer/'launch.json')]['gpus']=[0,1,2,3,4,6]
        if kind=='outer_UUID':records[str(outer/'launch.json')]['uuids']=list(reversed(plan['GPU_UUIDs']))
        if kind=='outer_source_registry':records[str(outer/'launch.json')]['source_sha256']={}
        if kind=='outer_job_SHA':records[str(outer/'launch.json')]['job_sha256']='0'*64
        if kind=='controller_PID':records[str(outer/'launch.json')]['pid']=101
        callback=FunctionType(function.__code__,ns,'queued_leases')
        try:
            value=callback(output,plan,ap_path,'candidate')
        except ValueError as error:
            assert kind!='positive';controls[kind]=dict(rejected=True,message=str(error))
        else:assert kind=='positive' and value['source_closure_exact'];controls[kind]=dict(passed=True)
        finally:builtins.__import__=state['original_import']
    return controls


def launch_source():
    predecessor=HERE/'sft31-current-gate-up-base-cache-resume-20261010-integration-launch-proof-v2.py'
    assert ref(predecessor)['sha256']=='b2bc527c32e4de5815f9d7233986c76864180a221f48d0af707a44c04bd57cc8'
    control=load(predecessor,'frozen_actual_CAC_physical_entry_control')
    source=inspect.getsource(control.launch)
    changes=(("gate_up_cache_prerequisites=worker._cache_refs","combined_profile_prerequisites=worker._profile_refs"),
        ("'two_buffer_prefetch','gate_up_base_cache'","'two_buffer_prefetch','combined_profile'"),
        ("original=load(worker._cache_binding.OWNER,'launch_exact_original_owner')","original=load(HERE/'sft31-current-packed-frozen-owner-resume-20261009-owner-v1.py','launch_exact_original_owner')"),
        ('nested=component.nested_source(ready,worker,worker._cache_binding,fake)','nested=component.nested_source(ready,worker)'),
        ("('validate_cache_transition','_cache_build_route','grouped_sources')","('validate_profile_transition','_profile_build_route','ProfileRuntime','install','export','restore')"),
        ("ns.pop('validate_cache_transition')","ns.pop('validate_profile_transition')"),
        ("assert frame.f_globals['_gate_up_cache_marker'] and frame.f_globals['_gate_up_cache_terminal']","assert frame.f_globals['_profile_install'] and frame.f_globals['_profile_export'] and frame.f_globals['_profile_restore']"),
        ("name 'validate_cache_transition' is not defined","name 'validate_profile_transition' is not defined"))
    for before,after in changes:
        assert source.count(before)==1,(before,source.count(before));source=source.replace(before,after,1)
    old="""            ready_record.append(nested(selected,admitted,'after_ready_failure',fake,geometry,original))
            raise StopBeforeModel()"""
    new="""            lease_state.append(lease_collaborators(frame.f_globals,worker,admitted,ap_path,sha,read))
        if event=='return' and frame.f_code.co_name=='queued_leases' and 'ancestor_lock_witness' in frame.f_code.co_names:
            assert arg['source_closure_exact'] and arg['passed'] and lease_state[-1]['witnesses']
            calls.append('complete_actual_nested_queued_leases_before_model')
            builtins.__import__=lease_state[-1]['original_import']
            selected=NS(**ns)
            ready_record.append(nested(selected,admitted,'after_ready_failure',fake,geometry,original))
            raise StopBeforeModel()"""
    assert source.count(old)==1;source=source.replace(old,new,1)
    source=source.replace("        if event!='call':return trace","        if event not in ('call','return'):return trace",1)
    source=source.replace("and frame.f_globals.get('AP')==ap_path:","and frame.f_globals.get('AP')==ap_path and not lease_state:",1)
    source=source.replace("        if frame.f_globals is ns and frame.f_code.co_name=='admission':",
        "        if event=='call' and frame.f_code.co_name=='main' and frame.f_globals.get('__file__')==str(worker.ENTRY) and lease_state:\n            frame.f_globals['os']=lease_state[-1]['os_view']\n        if event=='call' and frame.f_globals is ns and frame.f_code.co_name=='admission':",1)
    source=source.replace("    calls=[];ready_record=[];old_argv=sys.argv[:]","    calls=[];ready_record=[];lease_state=[];old_argv=sys.argv[:];original_import=builtins.__import__",1)
    source=source.replace('    original_read,original_sha=worker.read,worker.sha','    ap_bytes=json.dumps(admitted,sort_keys=True).encode()\n    original_read,original_sha=worker.read,worker.sha',1)
    source=source.replace('        if resolved==prep_path:return hashlib.sha256(prep_bytes).hexdigest()',
        '        if resolved==ap_path:return hashlib.sha256(ap_bytes).hexdigest()\n        if resolved==prep_path:return hashlib.sha256(prep_bytes).hexdigest()',1)
    source=source.replace("        sys.settrace(None);sys.argv=old_argv","        sys.settrace(None);sys.argv=old_argv;builtins.__import__=original_import",1)
    source=source.replace("['actual_new_admission','actual_selected_child_before_first_model_statement']","['actual_new_admission','actual_selected_child_before_first_model_statement','actual_new_admission','actual_new_admission','complete_actual_nested_queued_leases_before_model']",1)
    source=source.replace("actual_physical_main=True,","actual_physical_main=True,actual_complete_nested_queued_leases=True,lease_descriptor_state=[{key:value[key] for key in ('witnesses','imports','writers','held_manifest_path','actual_OFD_lease_earned','actual_queue_reads','actual_process_stat_reads')} for value in lease_state],",1)
    namespace={**control.launch.__globals__,'PREFIX':PREFIX,'load':load,'ref':ref,'builtins':builtins,'lease_collaborators':lease_collaborators}
    filename=str(HERE/(PREFIX+'launch-proof-v2.py'))+':exact_physical_entry_control_inverse'
    import linecache
    linecache.cache[filename]=(len(source),None,source.splitlines(keepends=True),filename)
    exec(compile(source,filename,'exec'),namespace);return namespace['launch']


def main():
    resource.setrlimit(resource.RLIMIT_AS,(4<<30,4<<30));resource.setrlimit(resource.RLIMIT_CPU,(110,110))
    assert os.sched_getaffinity(0)=={43} and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    sys.dont_write_bytecode=True;sys.pycache_prefix=str(HERE/(PREFIX+'NEVER_CREATED_LAUNCH_PYC'))
    opened={}
    def audit(event,values):
        if event=='import':assert not values[0].startswith(('torch','transformers','triton','numpy','safetensors','pynvml'))
        if event!='open' or not isinstance(values[0],(str,bytes)):return
        path=Path(values[0]).resolve();mode=values[1]
        if isinstance(mode,str) and any(flag in mode for flag in ('w','a','+')):
            assert path==HERE/(PREFIX+'launch-proof-v2.json');return
        if not path.is_file():return
        assert path.suffix in ('.py','.json','.md') or str(path)=='/proc/sys/kernel/random/boot_id'
        assert '/results/' not in str(path) and '/gpu_queue/' not in str(path) and path.stat().st_size<=16*1024**2
        opened[str(path)]=opened.get(str(path),0)+path.stat().st_size;assert sum(opened.values())<=32*1024**2
    sys.addaudithook(audit);begin=time.perf_counter()
    prepare=load(HERE/(PREFIX+'prepare-v2.py'),'profile_actual_launch_prepare');worker=prepare.worker
    prep=prepare.build();launch=launch_source()
    checks=dict(actual_physical_main_normal_ready=launch(worker,prep),missing_guard_before_actual_admission=launch(worker,prep,True))
    # Physical positive control above executes the actual inherited pristine earned-key comparison.
    # This negative repeats the same physical entry with the earned diagnostic declaration removed.
    bad=deepcopy(prep);bad['declared_earned_field_changes'].remove('combined_profile')
    try:launch(worker,bad)
    except ValueError as error:assert str(error)=='Exact declared source/cohort/clock/bounds differences only'
    else:raise AssertionError('Missing earned profiler declaration reached model boundary')
    checks['actual_physical_missing_earned_declaration_rejected']=True
    checks['real_nested_queued_leases_positive_and_ten_negatives']=queued_controls(worker,prep)
    result=dict(schema='fresh_combined_profiler_physical_entry_source_proof_v2',passed=True,source_only=True,default_off=True,
        dispatch_allowed=False,framework_imports=0,GPU_calls=0,model_calls=0,payload_reads=0,runtime_reads=0,queue_calls=0,
        actual_root_admission_executed=False,actual_GPU_correlation_earned=False,checks=checks,
        source_admission_scope='Actual physical __main__, parser, inherited source/protected-field admission bodies and selected factory/normal readiness. Exact known source digest map and strict virtual PREP/AP/review are collaborators; no external root admission is earned.',
        reviewed_source_sha256={path:ref(path)['sha256'] for path in opened if path!='/proc/sys/kernel/random/boot_id'},
        resource_receipt=dict(CPU_affinity=[43],CUDA_VISIBLE_DEVICES='',math_threads=1,RAM_hard_bytes=4<<30,wall_hard_seconds=120,
            wall_seconds=time.perf_counter()-begin,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,source_metadata_open_logical_bytes=sum(opened.values())))
    target=HERE/(PREFIX+'launch-proof-v2.json');assert not target.exists();worker.write(target,result)
    print(json.dumps(dict(passed=True,resource_receipt=result['resource_receipt'])))


if __name__=='__main__':main()
