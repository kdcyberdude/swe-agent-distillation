"""Minimal native activity inverse and actual physical/full Ready source regression."""
from copy import deepcopy
import ast
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import resource
import sys
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
PREFIX='sft31-current-combined-route-profile-resume-20261010-'


def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def main():
    resource.setrlimit(resource.RLIMIT_AS,(4<<30,4<<30));resource.setrlimit(resource.RLIMIT_CPU,(110,110))
    assert os.sched_getaffinity(0)=={43} and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    sys.dont_write_bytecode=True;sys.pycache_prefix=str(HERE/(PREFIX+'NEVER_CREATED_V4_PYC'))
    opened={}
    def audit(event,values):
        if event=='import':assert not values[0].startswith(('torch','transformers','triton','numpy','safetensors','pynvml'))
        if event!='open' or not isinstance(values[0],(str,bytes)):return
        path=Path(values[0]).resolve();mode=values[1]
        if isinstance(mode,str) and any(flag in mode for flag in ('w','a','+')):
            assert path==HERE/(PREFIX+'proof-v4.json');return
        if not path.is_file():return
        assert path.suffix in ('.py','.pyi','.h','.json','.md') or str(path)=='/proc/sys/kernel/random/boot_id'
        assert '/results/' not in str(path) and '/gpu_queue/' not in str(path) and path.stat().st_size<=16*1024**2
        opened[str(path)]=opened.get(str(path),0)+path.stat().st_size;assert sum(opened.values())<=32*1024**2
    sys.addaudithook(audit);begin=time.perf_counter()
    prepare=load(HERE/(PREFIX+'prepare-v4.py'),'native_activity_prepare4');worker=prepare.worker
    controller=load(HERE/(PREFIX+'controller-v4.py'),'native_activity_controller4')
    plan=prepare.build();prior=worker.read(HERE/(PREFIX+'prepare-integration-v3.json'))
    allowed={'schema','prepared_utc','job_label','source_sha256','root_binding','held_commands','future_queue_schema',
        'source_check','source_preparation_verification','combined_profile','combined_profile_prerequisites'}
    assert set(plan)==set(prior) and all(plan[key]==value for key,value in prior.items() if key not in allowed)
    assert plan['declared_earned_field_changes']==prior['declared_earned_field_changes']
    expected_profile={**prior['combined_profile'],'CPU_activities':worker._cpu4,'CUDA_activities':worker._cuda4,
        'native_cuda_sync_events':True,'cuda_event_native_filter_collected':False}
    assert plan['combined_profile']==expected_profile
    assert plan['combined_profile_prerequisites']=={**prior['combined_profile_prerequisites'],
        'native_activity_filter_compatibility':worker._compat_ref4}
    assert all(plan['source_sha256'][path]==digest for path,digest in prior['source_sha256'].items())
    assert worker._inverse4==worker._original4 and controller._inverse4==controller._original4
    tools=worker._v1;inverse=tools.changed_source
    for before,after in reversed(tools.activity_changes):inverse=inverse.replace(after,before,1)
    assert inverse==tools.original_source and tools.CPU_ACTIVITIES==worker._cpu4 and tools.CUDA_ACTIVITIES==worker._cuda4
    class Config:
        def __init__(self,**values):self.values=values
    from types import SimpleNamespace as NS
    options=tools.profile_config(NS(_C=NS(_profiler=NS(_ExperimentalConfig=Config)))).values
    assert options==dict(trace_only=True,disable_external_correlation=False,capture_overload_names=False,enable_cuda_sync_events=True)
    assert worker.calibration_source()==worker._bootstrap4['_source3'].split('def calibration_source():',1)[1].split('def _profile_build_route',1)[0].split("return '''",1)[1].rsplit("'''",1)[0]
    route=worker.build_route(plan,None);prior_route=worker._ready.build_route(plan,None)
    original=prior_route.namespace['training_source'](Path(plan['selected_worker_snapshot']).read_text(),'candidate')
    changed=route.namespace['training_source'](Path(plan['selected_worker_snapshot']).read_text(),'candidate')
    assert hashlib.sha256(original.encode()).hexdigest()=='c1f300403fc648ef63862db5c3a912d5adffbf1912a718d119b4ae07a65e499e'
    old_cpu=['user_annotation'];old_cuda=['kernel','gpu_memcpy','gpu_memset','external_correlation','cuda_runtime','cuda_driver','gpu_user_annotation','cuda_sync','cuda_event','overhead']
    old_profiled=changed.replace(repr(worker._cpu4),repr(old_cpu),1).replace(repr(worker._cuda4),repr(old_cuda),1)
    assert hashlib.sha256(old_profiled.encode()).hexdigest()==prior['source_check']['executed_training_source_sha256']
    assert hashlib.sha256(changed.encode()).hexdigest()==plan['source_check']['executed_training_source_sha256']
    assert changed.count(repr(worker._cpu4))==changed.count(repr(worker._cuda4))==1
    assert worker.calibration_source().count('torch.cuda.synchronize()')==2
    assert worker.calibration_source().count("e.get('cat')=='user_annotation'")==1
    assert worker.calibration_source().count("e.get('cat')=='gpu_user_annotation'")==1
    render=load(HERE/'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-render-fix-proof-v2.py','native_activity_original_main_renderer')
    sources=dict(outer=route.namespace['raw_outer_source'](inspect.getsource(route.namespace['original'].run)),main=route.namespace['route_main_source'](
        render.function_source(HERE/'sft31_time_to_equivalent_quality_resume_20261008_worker_v1.py','main')),
        tensor=changed,controller=controller.controller_source(plan))
    rendered={}
    for key,source in sources.items():compile(ast.parse(source),key,'exec');rendered[key]=dict(bytes=len(source.encode()),sha256=hashlib.sha256(source.encode()).hexdigest())
    assert route.namespace['__file__']==str(worker.ENTRY) and route.run.__globals__ is route.namespace
    assert route.namespace['queued_leases'].__globals__ is route.namespace
    physical=load(HERE/(PREFIX+'launch-proof-v2.py'),'frozen_native_activity_physical_tools')
    launch=physical.launch_source();checks=launch(worker,plan)
    assert checks['actual_complete_nested_queued_leases'] and worker.ENTRY==HERE/(PREFIX+'worker-v4.py')
    predicate_node=next(node for node in ast.walk(ast.parse(worker._admission_source)) if isinstance(node,ast.Expr)
        and isinstance(node.value,ast.Call) and len(node.value.args)>1 and isinstance(node.value.args[1],ast.Constant)
        and node.value.args[1].value=='AP exact protected registry')
    predicate=compile(ast.Module(body=[predicate_node],type_ignores=[]),'actual_AP_exact_registry_v4','exec')
    expected={**plan['source_sha256'],'strict_virtual_PREP':'p','strict_virtual_review':'r'}
    context=dict(plan={'source_sha256':expected},prep=plan,PREP='strict_virtual_PREP',sha=lambda path:'p',
        review=dict(path='strict_virtual_review',sha256='r'),require=worker.require)
    exec(predicate,context);negatives=[]
    for path in (worker._compat_ref4['path'],str(HERE/(PREFIX+'worker-v3.py')),str(HERE/(PREFIX+'proof-v3.json'))):
        bad=dict(expected);bad.pop(path)
        try:exec(predicate,{**context,'plan':{'source_sha256':bad}})
        except ValueError:negatives.append('missing prepared source '+path)
        else:raise AssertionError('Unprepared prerequisite accepted')
    for key in ('CPU_activities','CUDA_activities','native_cuda_sync_events','cuda_event_native_filter_collected'):
        bad=deepcopy(plan);bad['combined_profile'][key]=None
        try:worker.validate_profile_transition(bad)
        except ValueError:negatives.append('wrong native activity '+key)
        else:raise AssertionError('Unreviewed native configuration accepted')
    compatibility=worker._mount_pinned(worker._compat_ref4)
    assert compatibility['passed'] and not compatibility['strict_no_native_CUDA_query_compliance_passed']
    project_opened=[path for path in opened if Path(path).is_relative_to(ROOT)]
    assert all(path in plan['source_sha256'] for path in project_opened)
    result=dict(schema='fresh_combined_profiler_native_activity_source_proof_v4',passed=True,source_only=True,default_off=True,dispatch_allowed=False,
        framework_imports=0,GPU_calls=0,payload_reads=0,runtime_reads=0,queue_calls=0,actual_root_admission_executed=False,actual_GPU_correlation_earned=False,
        gates=dict(exact_private_source_tools_native_group_config_inverse=True,whole_V3_worker_controller_inverses=True,
            all_other_protected_math_corpus_objective_counts_fields_exact=True,original_tensor_program_exact_after_activity_inverse=True,
            mandatory_calibration_and_GPU_CPU_annotation_guards_exact=True,outer_main_tensor_controller_postfactory_parse_compile=True,
            actual_physical_main_full_admission_namespace_nested_leases_normal_Ready=True,all_predecessor_sources_prepared=True,
            actual_CPU_parser_static_CUDA_evidence_pinned_with_native_query_caveat=True,new_filter_and_prerequisite_negatives_rejected=True,
            unchanged_observer_runtime_quota_cleanup_controls_reused=True,source_only_resource_bound=True),
        checks=checks,rendered=rendered,tensor_inverse=dict(original_sha256=hashlib.sha256(original.encode()).hexdigest(),
            original_profiled_sha256=hashlib.sha256(old_profiled.encode()).hexdigest(),profiled_sha256=hashlib.sha256(changed.encode()).hexdigest(),whole_math_source_inverse=True),
        compatibility_receipt=worker._compat_ref4,native_CUDA_query_caveat=compatibility['execution_caveats'],
        unsupported_CUDA_EVENT='UNKNOWN/not collected as separate native GPU event activity; runtime/driver API calls cannot establish GPU wait durations',
        negative_controls=negatives,changed_protected_fields=['combined_profile','combined_profile_prerequisites'],new_protected_fields=[],
        reused_source_evidence=[prepare.ref(HERE/(PREFIX+suffix)) for suffix in ('proof-v2.json','launch-proof-v2.json','proof-v3.json','independent-review-v3.json')],
        reviewed_source_sha256={path:plan['source_sha256'][path] for path in project_opened},
        remaining_holds=['Independent V4 review/root actual source admission','Actual CUDA sparse calibration/full original6 C0/runtime/descriptor/source closure',
            'V4 source-bound support/decoder successors and independent review','No instrumented-comparable MFU/performance/quality promotion'],
        resource_receipt=dict(CPU_affinity=[43],CUDA_VISIBLE_DEVICES='',math_threads=1,RAM_hard_bytes=4<<30,wall_hard_seconds=120,
            wall_seconds=time.perf_counter()-begin,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,source_metadata_open_logical_bytes=sum(opened.values())))
    target=HERE/(PREFIX+'proof-v4.json');assert not target.exists();worker.write(target,result)
    print(json.dumps(dict(passed=True,resource_receipt=result['resource_receipt'])))


if __name__=='__main__':main()
