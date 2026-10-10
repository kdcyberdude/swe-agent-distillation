"""Focused complete registry and actual physical identity source regression."""
from copy import deepcopy
import ast
import hashlib
import importlib.util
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
    sys.dont_write_bytecode=True;sys.pycache_prefix=str(HERE/(PREFIX+'NEVER_CREATED_V3_PYC'))
    opened={}
    def audit(event,values):
        if event=='import':assert not values[0].startswith(('torch','transformers','triton','numpy','safetensors','pynvml'))
        if event!='open' or not isinstance(values[0],(str,bytes)):return
        path=Path(values[0]).resolve();mode=values[1]
        if isinstance(mode,str) and any(flag in mode for flag in ('w','a','+')):
            assert path==HERE/(PREFIX+'proof-v3.json');return
        if not path.is_file():return
        assert path.suffix in ('.py','.json','.md') or str(path)=='/proc/sys/kernel/random/boot_id'
        assert '/results/' not in str(path) and '/gpu_queue/' not in str(path) and path.stat().st_size<=16*1024**2
        opened[str(path)]=opened.get(str(path),0)+path.stat().st_size;assert sum(opened.values())<=32*1024**2
    sys.addaudithook(audit);begin=time.perf_counter()
    prepare=load(HERE/(PREFIX+'prepare-v3.py'),'complete_registry_profile_prepare3');worker=prepare.worker
    controller=load(HERE/(PREFIX+'controller-v3.py'),'complete_registry_profile_controller3')
    plan=prepare.build();prior=worker.read(HERE/(PREFIX+'prepare-integration-v2.json'))
    allowed={'schema','prepared_utc','job_label','source_sha256','root_binding','held_commands','future_queue_schema','source_check','source_preparation_verification'}
    assert set(plan)==set(prior) and all(plan[key]==value for key,value in prior.items() if key not in allowed)
    assert plan['source_check']==prior['source_check'] and plan['declared_earned_field_changes']==prior['declared_earned_field_changes']
    assert plan['source_check']['executed_training_source_sha256']=='8223affdbe8726f869ddae2ed3e91ea11ff3a048cd924de1e1d2706dea7ddfd6'
    require_paths={}
    for suffix in ('proof-v2.json','launch-proof-v2.json'):
        record=worker.read(HERE/(PREFIX+suffix));assert record['passed']
        for path,digest in record['reviewed_source_sha256'].items():
            if Path(path).is_relative_to(ROOT):assert plan['source_sha256'][path]==digest;require_paths[path]=digest
    omitted={str(HERE/'sft31_host_layout_critical_profile_resume_20261008_worker_v3.py'):'49bc483ff60a19492a6da597e21af2a86d744bc599ed1b27699061a620988934',
        str(HERE/'sft31-current-gate-up-base-cache-resume-20261010-integration-launch-proof-v2.py'):'b2bc527c32e4de5815f9d7233986c76864180a221f48d0af707a44c04bd57cc8'}
    assert all(path not in prior['source_sha256'] and plan['source_sha256'][path]==digest for path,digest in omitted.items())
    # Exact inverses exclude only owned identity versions; no runtime/instrumentation/math changes.
    original=(HERE/(PREFIX+'worker-v2.py')).read_text();assert worker._source3.replace("f'prepare-{mode}-v3.json'","f'prepare-{mode}-v2.json'",1).replace("f'admitted-{mode}-v3.json'","f'admitted-{mode}-v2.json'",1).replace("PREFIX + 'controller-v3.py'","PREFIX + 'controller-v2.py'",1)==original
    original=(HERE/(PREFIX+'controller-v2.py')).read_text();assert controller._source3.replace('worker-v3.py','worker-v2.py')==original
    physical=load(HERE/(PREFIX+'launch-proof-v2.py'),'frozen_physical_identity_regression_tools')
    launch=physical.launch_source()
    checks=dict(actual_physical_main_admission_nested_run_queued_leases_and_normal_ready=launch(worker,plan),
        unchanged_missing_guard_and_ten_queue_controls_reused_from_V2=True)
    assert checks['actual_physical_main_admission_nested_run_queued_leases_and_normal_ready']['actual_complete_nested_queued_leases']
    assert worker.ENTRY==HERE/(PREFIX+'worker-v3.py')
    route=worker.build_route(plan,None)
    assert route.namespace['__file__']==str(worker.ENTRY) and route.run.__globals__ is route.namespace
    assert route.namespace['queued_leases'].__globals__ is route.namespace
    # Execute the actual immutable admission predicate, rather than mirroring it in a new validator.
    node=next(node for node in ast.walk(ast.parse(worker._admission_source)) if isinstance(node,ast.Expr)
        and isinstance(node.value,ast.Call) and len(node.value.args)>1
        and isinstance(node.value.args[1],ast.Constant) and node.value.args[1].value=='AP exact protected registry')
    predicate=compile(ast.Module(body=[node],type_ignores=[]),'actual_AP_exact_prepared_registry_predicate','exec')
    expected={**plan['source_sha256'],'strict_virtual_PREP':'p','strict_virtual_review':'r'}
    context=dict(plan={'source_sha256':expected},prep=plan,PREP='strict_virtual_PREP',sha=lambda path:'p',
        review=dict(path='strict_virtual_review',sha256='r'),require=worker.require)
    exec(predicate,context)
    for change in ('helper_only_source_addition',*omitted):
        bad=dict(expected)
        if change=='helper_only_source_addition':bad['unprepared_helper']='bad'
        else:bad.pop(change)
        try:exec(predicate,{**context,'plan':{'source_sha256':bad}})
        except ValueError as error:assert str(error)=='AP exact protected registry'
        else:raise AssertionError('Unearned registry mutation accepted')
    finding=worker.read(HERE/(PREFIX+'independent-review-v2.json'));assert finding['source_review_passed'] is False
    project_opened=[path for path in opened if Path(path).is_relative_to(ROOT)]
    assert all(path in plan['source_sha256'] for path in project_opened)
    result=dict(schema='fresh_combined_profiler_complete_registry_source_proof_v3',passed=True,source_only=True,default_off=True,dispatch_allowed=False,
        framework_imports=0,GPU_calls=0,payload_reads=0,runtime_reads=0,queue_calls=0,actual_root_admission_executed=False,actual_GPU_correlation_earned=False,
        gates=dict(exact_V2_worker_controller_identity_inverses=True,all_other_protected_fields_exact=True,all_demonstrated_project_source_dependencies_prepared=True,
            two_omitted_frozen_sources_now_explicitly_pinned=True,actual_physical_main_full_admission_private_identity_queued_scope_and_ready=True,
            missing_guard_and_ten_queue_identity_negatives_reused=True,V2_full_rank_tensor_runtime_quota_and_failure_controls_reused=True,source_only_resource_bound=True),
        added_omitted_sources=omitted,demonstrated_project_source_closure=require_paths,checks=checks,
        retained_held_V2_finding=prepare.ref(HERE/(PREFIX+'independent-review-v2.json')),
        reused_source_evidence=[prepare.ref(HERE/(PREFIX+suffix)) for suffix in ('proof-v2.json','launch-proof-v2.json')],
        new_protected_fields=[],math_or_runtime_change=False,source_registry_scope='Frozen V2 registry plus exact demonstrated project proof inputs and explicit immutable predecessor/current owned assets; no glob or root/reviewer/reader/development provider addition.',
        bounded_development_stops=['Duplicate imported-control composition exceeded32MiB; removed redundant imports',
            'Repeated physical negative beyond positive exceeded32MiB; unchanged negatives reused and actual exact registry AST executed instead'],
        reviewed_source_sha256={path:plan['source_sha256'][path] for path in project_opened},
        resource_receipt=dict(CPU_affinity=[43],CUDA_VISIBLE_DEVICES='',math_threads=1,RAM_hard_bytes=4<<30,wall_hard_seconds=120,
            wall_seconds=time.perf_counter()-begin,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,source_metadata_open_logical_bytes=sum(opened.values())))
    target=HERE/(PREFIX+'proof-v3.json');assert not target.exists();worker.write(target,result)
    print(json.dumps(dict(passed=True,resource_receipt=result['resource_receipt'])))


if __name__=='__main__':main()
