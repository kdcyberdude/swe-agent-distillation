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
    resource.setrlimit(resource.RLIMIT_AS,(512<<20,512<<20));resource.setrlimit(resource.RLIMIT_CPU,(55,55))
    assert os.sched_getaffinity(0)=={43} and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    sys.dont_write_bytecode=True;sys.pycache_prefix=str(HERE/(PREFIX+'NEVER_CREATED_V6_PYC'))
    opened={}
    def audit(event,values):
        if event=='import':assert not values[0].startswith(('torch','transformers','triton','numpy','safetensors','pynvml'))
        if event!='open' or not isinstance(values[0],(str,bytes)):return
        path=Path(values[0]).resolve();mode=values[1]
        if isinstance(mode,str) and any(flag in mode for flag in ('w','a','+')):
            assert path==HERE/(PREFIX+'source-proof-v6.json');return
        if not path.is_file():return
        assert path.suffix in ('.py','.pyi','.h','.json','.md') or str(path)=='/proc/sys/kernel/random/boot_id'
        assert '/results/' not in str(path) and '/gpu_queue/' not in str(path) and path.stat().st_size<=16*1024**2
        opened[str(path)]=opened.get(str(path),0)+path.stat().st_size;assert sum(opened.values())<=32*1024**2
    sys.addaudithook(audit);begin=time.perf_counter()
    prepare=load(HERE/(PREFIX+'prepare-v6.py'),'native_activity_prepare4');worker=prepare.worker
    controller=load(HERE/(PREFIX+'controller-v6.py'),'native_activity_controller4')
    plan=prepare.build();prior=worker.read(HERE/(PREFIX+'prepare-integration-v5.json'))
    allowed={'schema','prepared_utc','job_label','source_sha256','root_binding','held_commands','future_queue_schema',
        'source_check','source_preparation_verification','combined_profile','combined_profile_prerequisites'}
    assert set(plan)==set(prior) and all(plan[key]==value for key,value in prior.items() if key not in allowed)
    assert plan['declared_earned_field_changes']==prior['declared_earned_field_changes']
    expected_profile={**prior['combined_profile'],'trace_cap_bytes_per_rank':1024*2**20,'artifact_cap_bytes_per_rank':1088*2**20,'controller_output_cap_bytes':8*2**30}
    assert plan['combined_profile']==expected_profile
    assert plan['combined_profile_prerequisites']==prior['combined_profile_prerequisites']
    assert all(plan['source_sha256'][path]==digest for path,digest in prior['source_sha256'].items())
    assert worker._inverse6==worker._original6 and controller._inverse6==controller._original6
    tools=worker._v1;inverse=tools.changed_source
    for before,after in reversed(tools.budget_changes):inverse=inverse.replace(after,before,1)
    assert inverse==tools.budget_original_source
    assert tools.CPU_ACTIVITIES==worker._cpu4 and tools.CUDA_ACTIVITIES==worker._cuda4
    assert worker.TRACE_CAP==1024*2**20 and worker.ARTIFACT_CAP==1088*2**20
    assert worker.COMPANION_CAP==4*2**20 and worker.CALL_CAP==16384
    assert worker.calibration_source()==worker._bootstrap6['_source5'].split('def calibration_source():',1)[1].split('def _profile_build_route',1)[0].split("return '''",1)[1].rsplit("'''",1)[0]
    route=worker.build_route(plan,None);prior_route=worker._ready.build_route(plan,None)
    original=prior_route.namespace['training_source'](Path(plan['selected_worker_snapshot']).read_text(),'candidate')
    changed=route.namespace['training_source'](Path(plan['selected_worker_snapshot']).read_text(),'candidate')
    assert hashlib.sha256(original.encode()).hexdigest()=='c1f300403fc648ef63862db5c3a912d5adffbf1912a718d119b4ae07a65e499e'
    assert hashlib.sha256(changed.encode()).hexdigest()==prior['source_check']['executed_training_source_sha256']==plan['source_check']['executed_training_source_sha256']
    assert hashlib.sha256(changed.encode()).hexdigest()=='b5093976aad1b5785def2bf88ad8947f72abb5682b4d953828150db1213f8ec1'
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
    assert checks['actual_complete_nested_queued_leases'] and worker.ENTRY==HERE/(PREFIX+'worker-v6.py')
    predicate_node=next(node for node in ast.walk(ast.parse(worker._admission_source)) if isinstance(node,ast.Expr)
        and isinstance(node.value,ast.Call) and len(node.value.args)>1 and isinstance(node.value.args[1],ast.Constant)
        and node.value.args[1].value=='AP exact protected registry')
    predicate=compile(ast.Module(body=[predicate_node],type_ignores=[]),'actual_AP_exact_registry_v4','exec')
    expected={**plan['source_sha256'],'strict_virtual_PREP':'p','strict_virtual_review':'r'}
    context=dict(plan={'source_sha256':expected},prep=plan,PREP='strict_virtual_PREP',sha=lambda path:'p',
        review=dict(path='strict_virtual_review',sha256='r'),require=worker.require)
    exec(predicate,context);negatives=[]
    for path in (worker._screen_ref5['path'],str(HERE/(PREFIX+'worker-v5.py')),str(HERE/(PREFIX+'source-proof-v5.json'))):
        bad=dict(expected);bad.pop(path)
        try:exec(predicate,{**context,'plan':{'source_sha256':bad}})
        except ValueError:negatives.append('missing prepared source '+path)
        else:raise AssertionError('Unprepared prerequisite accepted')
    for key in ('trace_cap_bytes_per_rank','artifact_cap_bytes_per_rank','controller_output_cap_bytes'):
        bad=deepcopy(plan);bad['combined_profile'][key]=None
        try:worker.validate_profile_transition(bad)
        except ValueError:negatives.append('wrong exact capture budget '+key)
        else:raise AssertionError('Unreviewed native configuration accepted')
    evidence=worker._mount_pinned(worker._screen_ref5)
    assert evidence['passed'] and evidence['size_category_screen_only'] and not evidence['actual_runtime_support_eligible']
    assert evidence['screen_receipt_is_not_decoder_support'] and evidence['gates']['truncated_tail_and_unclosed_array_retained']
    descriptors=load(HERE/(PREFIX+'proof-v2.py'),'frozen_export_quota_descriptors5')
    export_checks=descriptors.export_checks(worker)
    controller_checks=descriptors.controller_checks(controller,worker,plan)
    from types import FunctionType,SimpleNamespace as NS
    M=descriptors.MemoryPath
    def boundary_and_overshoot_checks():
        # Tiny RAM descriptor strings represent stat sizes, never actual256MiB payloads.
        M.files={};M.sizes={};M.directories=set();data='{"traceEvents":[]}'
        output=M('owned_V5_controller_RAM');records={};result=dict(measured_loop=dict(profiling_diagnostic=True,comparable_with_unprofiled=False),per_rank=[])
        for rank in range(6):
            result['per_rank'].append(dict(rows=[dict(profiled=value) for value in plan['expected_profile_counts']['profiled_rows_by_rank']]))
            directory=output/'combined-route-profile'/f'rank{rank}';trace=directory/'Adam1.trace.json';M.files[str(trace)]=data;M.sizes[str(trace)]=worker.TRACE_CAP
            records[str(directory/'ledger.json')]=dict(rank=rank,GPU_UUID=plan['GPU_UUIDs'][rank],completed=True,methods_restored=True,
                failures=[],diagnostic_only=True,comparable_with_unprofiled=False,trace_bytes=worker.TRACE_CAP,trace_sha256=hashlib.sha256(data.encode()).hexdigest(),calls=[])
            records[str(output/f'rank{rank}.sparse-calibration-ledger.json')]=dict(passed=True,rank=rank,trace_bytes=256*1024)
        surrogate=NS(ARTIFACT_CAP=worker.ARTIFACT_CAP,TRACE_CAP=worker.TRACE_CAP,CALL_CAP=worker.CALL_CAP,
            read=lambda path:records[str(path)],sha=lambda path:hashlib.sha256(M.files[str(path)].encode()).hexdigest())
        callback=FunctionType(controller.verify_profile.__code__,{**controller.verify_profile.__globals__,'worker':surrogate},'verify_profile')
        callback(output,plan,result)
        for rank in range(6):
            directory=output/'combined-route-profile'/f'rank{rank}';trace=directory/'Adam1.trace.json';ledger=records[str(directory/'ledger.json')]
            M.sizes[str(trace)]=worker.TRACE_CAP+1;ledger['trace_bytes']=worker.TRACE_CAP+1
            try:callback(output,plan,result)
            except ValueError:negatives.append('actual per-rank stat cap '+str(rank))
            else:raise AssertionError('Oversized trace stat accepted')
            M.sizes[str(trace)]=worker.TRACE_CAP;ledger['trace_bytes']=worker.TRACE_CAP
        # Native writer uses a fixed .tmp path on failure; no final-size or zero-partial claim is earned.
        M.files={};M.sizes={};M.directories=set();limits=[(-1,-1)];handlers=['old'];opens=[]
        resource_=NS(RLIMIT_FSIZE=1,getrlimit=lambda _:limits[0],setrlimit=lambda _,value:limits.__setitem__(0,value))
        signal_=NS(SIGXFSZ=1,getsignal=lambda _:handlers[0],signal=lambda _,value:handlers.__setitem__(0,value))
        registry=dict(restores=[],restored=False,calls=[],rank=0,GPU_UUID='metadata-only',boot_id='descriptor',device={},host_clocks_before={},raw_PG_identity=1,default_FSDP_PG_identity=2,failures=[])
        primary=OSError('Injected native1GiB export failure');original_open=M.open
        def native_export(path):
            assert limits[0]==(worker.TRACE_CAP,-1) and callable(handlers[0]);M.files[path+'.tmp']=data;M.sizes[path+'.tmp']=worker.TRACE_CAP+4096
            raise primary
        def no_open(self,*args):opens.append(str(self));raise AssertionError('Failure attempted a partial byte read')
        M.open=no_open;prof=NS(export_chrome_trace=native_export)
        callback=FunctionType(worker.export.__code__,{**worker.export.__globals__,'resource':resource_,'signal':signal_},'export')
        try:callback(prof,registry,M('owned_V5_export_RAM'),0)
        except OSError as error:
            assert error is primary and registry['retained_profiler'] is prof
            assert len(M.files)==1 and next(iter(M.files)).endswith('Adam1.trace.json.tmp')
            assert registry['failures']==[dict(stage='profiler_export',type='OSError',message=str(primary))]
            assert not opens and not hasattr(error,'__notes__')
        else:raise AssertionError('Native failed export accepted')
        finally:M.open=original_open
        assert limits[0]==(-1,-1) and handlers[0]=='old'
        return dict(all6_success_stat1GiB_and_calibration256KiB_boundary=True,all6_oversized_actual_stat_rejected=True,
            descriptor_sizes_only_no_real_trace_allocations=True,tmp_only_failed_export=dict(passed=True,
                exact_V5_failure_behavior=True,original_error_retained=True,partial_tmp_and_profiler_retained=True,
                limit_handler_restored=True,partial_byte_reads=0,partial_size_and_overshoot_claimed=False,
                actual_failure_size_requires_root_post_C0_final_and_tmp_stat=True))
    bounds=boundary_and_overshoot_checks()
    # Exercise both actual rendered whole-output predicates, including the failed V5 envelope.
    source6=sources['controller']
    guard_messages=('Bounded8GiB retained original6 diagnostic artifacts','Bounded8GiB final original6 diagnostic artifacts')
    guard_nodes=[next(node for node in ast.walk(ast.parse(source6)) if isinstance(node,ast.Expr) and isinstance(node.value,ast.Call)
        and len(node.value.args)>1 and isinstance(node.value.args[1],ast.Constant) and node.value.args[1].value==message) for message in guard_messages]
    class SizeDirectory:
        def __init__(self,sizes):self.sizes=sizes
        def rglob(self,pattern):
            assert pattern=='*'
            return [NS(is_file=lambda:True,stat=lambda value=value:NS(st_size=value)) for value in self.sizes]
    workload_sizes=[1088*2**20]*6+[351104240,128*2**20,32*2**20]
    successful_envelope=sum(workload_sizes);assert successful_envelope<8*2**30
    predicate_checks=[]
    for node in guard_nodes:
        predicate=compile(ast.Module(body=[node],type_ignores=[]),'actual_V6_whole_output_predicate','exec')
        for sizes in (workload_sizes,[8*2**30],[1613674803]):exec(predicate,dict(require=worker.require,output=SizeDirectory(sizes)))
        try:exec(predicate,dict(require=worker.require,output=SizeDirectory([8*2**30+1])))
        except ValueError:negatives.append(node.value.args[1].value+' rejects8GiB+1')
        else:raise AssertionError('Whole output cap bypassed')
        predicate_checks.append(dict(message=node.value.args[1].value,successful_1GiB_x6_and_state_source_metadata_envelope_bytes=successful_envelope,
            accepts_exact8GiB=True,rejects8GiB_plus1=True,file_scope='Every file under JOB/worker; final traces/native.tmp/state/adapters/source/metadata/logs',actual_job_files_opened=0))
    assert source6.count("<=8*2**30,'Bounded8GiB")==2 and "<=1*2**30,'Bounded1GiB" not in source6
    # Rendered whole-source inverse differs only in the owned worker name and the two cap expressions/messages.
    old_assign=next(node for node in ast.parse(controller._bootstrap6['_source5']).body if isinstance(node,ast.Assign)
        and any(isinstance(target,ast.Name) and target.id=='_source' for target in node.targets))
    old_ns=dict(_ready=controller._ready,OLD=worker.OLD,PREFIX=PREFIX)
    exec(compile(ast.Module(body=[old_assign],type_ignores=[]),'actual_V5_source_assignment_only','exec'),old_ns)
    old_function=next(node for node in ast.parse(old_ns['_source']).body if isinstance(node,ast.FunctionDef) and node.name=='controller_source')
    old_function_ns={**controller.controller_source.__globals__}
    exec(compile(ast.Module(body=[old_function],type_ignores=[]),'actual_V5_controller_source_function_only','exec'),old_function_ns)
    old_render=old_function_ns['controller_source'](prior)
    inverse_controller=source6.replace('worker-v6.py','worker-v5.py').replace("<=8*2**30,'Bounded8GiB retained original6 diagnostic artifacts'","<=1*2**30,'Bounded1GiB retained update1 artifacts'").replace("<=8*2**30,'Bounded8GiB final original6 diagnostic artifacts'","<=1*2**30,'Bounded1GiB final update1 artifacts'")
    assert inverse_controller==old_render
    old_guards=[next(node for node in ast.walk(ast.parse(old_render)) if isinstance(node,ast.Expr) and isinstance(node.value,ast.Call)
        and len(node.value.args)>1 and isinstance(node.value.args[1],ast.Constant) and node.value.args[1].value==message)
        for message in ('Bounded1GiB retained update1 artifacts','Bounded1GiB final update1 artifacts')]
    for node in old_guards:
        try:exec(compile(ast.Module(body=[node],type_ignores=[]),'original_V5_whole_output_predicate','exec'),dict(require=worker.require,output=SizeDirectory([1613674803])))
        except ValueError:pass
        else:raise AssertionError('Original V5 whole-job cap failure not reproduced')
    failure_ref=prepare.ref(HERE/(PREFIX+'actual-failure-observation-v5.json'))
    assert failure_ref['bytes']==16968 and failure_ref['sha256']=='39353f9939cd1650b9d86279ae3fd2b44a99ce5c6b3ea5566d06c5b96384f770'
    project_opened=[path for path in opened if Path(path).is_relative_to(ROOT)]
    assert all(path in plan['source_sha256'] for path in project_opened)
    result=dict(schema='fresh_combined_profiler_reconciled_envelope_source_proof_v6',passed=True,source_only=True,default_off=True,dispatch_allowed=False,
        framework_imports=0,GPU_calls=0,payload_reads=0,runtime_reads=0,queue_calls=0,actual_root_admission_executed=False,actual_GPU_correlation_earned=False,
        gates=dict(whole_V5_worker_controller_budget_identity_inverses=True,private_source_tool_budget_inverse=True,
            all_other_protected_math_corpus_objective_counts_fields_exact=True,tensor_program_and_sync_source_byte_identical=True,
            categories_and_tiny_calibration_byte_identical=True,outer_main_tensor_controller_postfactory_parse_compile=True,
            actual_physical_main_full_admission_namespace_nested_leases_normal_Ready=True,all_predecessor_sources_prepared=True,
            retained_partial_density_metadata_pinned_not_fit_or_correlation=True,new_budget_and_prerequisite_negatives_rejected=True,
            all6_successful_trace_stat_SHA_cleanup_and_original_six_counts_preserved=True,native_export_quota_tmp_only_retention_and_original_failure_code_exact=True,
            source_only_resource_bound=True,both_live_and_final_whole_output8GiB_predicates_and_inverse=True,original_V5_whole_output_failure_reproduced_metadata_only=True),
        checks=checks,rendered=rendered,tensor_inverse=dict(original_sha256=hashlib.sha256(original.encode()).hexdigest(),
            original_profiled_sha256=prior['source_check']['executed_training_source_sha256'],profiled_sha256=hashlib.sha256(changed.encode()).hexdigest(),whole_math_source_inverse=True),
        partial_density_receipt=worker._screen_ref5,actual_V5_failure_receipt=failure_ref,trace_fit_at1GiB_certified=False,
        whole_output_predicate_checks=predicate_checks,whole_rendered_controller_caps_identity_inverse=True,
        artifact_limits=dict(trace_success_cap_bytes_per_rank=worker.TRACE_CAP,artifact_success_cap_bytes_per_rank=worker.ARTIFACT_CAP,
            all6_trace_success_cap_bytes=6*worker.TRACE_CAP,whole_controller_output_cap_bytes=8*2**30,calibration_trace_cap_bytes=256*1024,companion_cap_bytes=worker.COMPANION_CAP,
            native_buffered_failure_overshoot_possible=True,actual_failure_partial_size_requires_root_post_C0_stat=True),
        export_checks=export_checks,controller_checks=controller_checks,boundary_and_overshoot_checks=bounds,
        negative_controls=negatives,changed_protected_fields=['combined_profile','combined_profile_prerequisites'],new_protected_fields=[],
        reused_source_evidence=[prepare.ref(HERE/(PREFIX+suffix)) for suffix in ('source-proof-v5.json','independent-review-v5.json','proof-v2.json','launch-proof-v2.json')],
        reviewed_source_sha256={path:plan['source_sha256'][path] for path in project_opened},
        remaining_holds=['Independent V6 review/root actual source admission','Actual CUDA sparse calibration/full original6 C0/runtime/descriptor/source closure',
            'V6 source-bound support/decoder successors and independent review','No instrumented-comparable MFU/performance/quality promotion'],
        resource_receipt=dict(CPU_affinity=[43],CUDA_VISIBLE_DEVICES='',math_threads=1,RAM_hard_bytes=512<<20,wall_hard_seconds=60,
            wall_seconds=time.perf_counter()-begin,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,source_metadata_open_logical_bytes=sum(opened.values())))
    target=HERE/(PREFIX+'source-proof-v6.json');assert not target.exists();worker.write(target,result)
    print(json.dumps(dict(passed=True,resource_receipt=result['resource_receipt'])))


if __name__=='__main__':main()
