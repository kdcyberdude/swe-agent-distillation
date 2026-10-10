"""Bounded source/config/inverse and disjoint interval regressions only."""
import ast
from contextlib import contextmanager
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import sys
import time
from types import SimpleNamespace as NS

HERE=Path(__file__).resolve().parent
PREFIX='sft31-current-combined-route-profile-resume-20261010-'


def ref(path):
    path=Path(path).resolve();data=path.read_bytes()
    return dict(path=str(path),bytes=len(data),sha256=hashlib.sha256(data).hexdigest())


def main():
    resource.setrlimit(resource.RLIMIT_AS,(4<<30,4<<30));resource.setrlimit(resource.RLIMIT_CPU,(110,110))
    assert os.sched_getaffinity(0)=={43} and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    sys.dont_write_bytecode=True;sys.pycache_prefix=str(HERE/(PREFIX+'NEVER_CREATED_PYC'))
    opened={}
    def audit(event,values):
        if event=='import':assert not values[0].startswith(('torch','transformers','triton','numpy','safetensors'))
        if event!='open' or not isinstance(values[0],(str,bytes)):return
        path=Path(values[0]).resolve();mode=values[1]
        if isinstance(mode,str) and any(flag in mode for flag in ('w','a','+')):
            assert path in (HERE/(PREFIX+'proof-v1.json'),HERE/(PREFIX+'preparation-v1.json'));return
        if not path.is_file():return
        assert path.stat().st_size<=16*1024**2 and path.suffix in ('.py','.json','.md','.h','.pyi')
        assert '/results/' not in str(path) and '/gpu_queue/' not in str(path)
        opened[str(path)]=opened.get(str(path),0)+path.stat().st_size;assert sum(opened.values())<=32*1024**2
    sys.addaudithook(audit);begin=time.perf_counter()
    worker_path=HERE/(PREFIX+'worker-v1.py');spec=importlib.util.spec_from_file_location('held_combined_profile_source',worker_path)
    worker=importlib.util.module_from_spec(spec);spec.loader.exec_module(worker)
    ready=worker.load_ready();ready_prefix='sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-ready-fix-'
    prep_path=HERE/(ready_prefix+'prepare-integration-v4.json');prep=json.loads(prep_path.read_text())
    route=ready.build_route(prep,None)
    selected=Path(prep['selected_worker_snapshot']).read_text()
    original=route.namespace['training_source'](selected,'candidate')
    assert hashlib.sha256(original.encode()).hexdigest()=='c1f300403fc648ef63862db5c3a912d5adffbf1912a718d119b4ae07a65e499e'
    transformed,inverse=worker.complete_update_source(original,ready);compile(ast.parse(transformed),'full_Adam1_profile','exec')
    profiler=worker.ROOT/'benchmarks/.venv/lib/python3.12/site-packages/torch/profiler/profiler.py'
    activity=worker.ROOT/'benchmarks/.venv/lib/python3.12/site-packages/torch/include/kineto/ActivityType.h'
    source=profiler.read_text();header=activity.read_text()
    assert 'activity_filters=self.activity_filters' in source and 'trace_only' in source
    assert all('"'+name+'"' in header for name in worker.CPU_ACTIVITIES+worker.CUDA_ACTIVITIES)
    parser=next(node for node in ast.parse(source).body if isinstance(node,ast.FunctionDef) and node.name=='_parse_activities')
    parser.returns=None
    for arg in parser.args.args:arg.annotation=None
    class Activity:
        CPU=object();CUDA=object()
    class A(Activity):pass
    # Exact parser AST checks activity subset structure without importing installed Torch.
    class ProfilerActivity:
        def __init__(self,label):self.label=label
    cpu,cuda=ProfilerActivity('CPU'),ProfilerActivity('CUDA')
    ns=dict(ProfilerActivity=ProfilerActivity);exec(compile(ast.Module(body=[parser],type_ignores=[]),'actual_activity_subset_parser','exec'),ns)
    groups,filters=ns['_parse_activities']([{cpu:worker.CPU_ACTIVITIES},{cuda:worker.CUDA_ACTIVITIES}])
    assert groups=={cpu,cuda} and filters=={cpu:set(worker.CPU_ACTIVITIES),cuda:set(worker.CUDA_ACTIVITIES)}
    result=worker.device_partition((0,20),[dict(start_ns=a,stop_ns=b,kind=k) for a,b,k in
        ((0,10,'compute'),(2,8,'compute'),(5,15,'raw_P2P'),(12,18,'FSDP_adapter'),(15,17,'copy'))])
    assert result['device_busy_union_ns']==18 and result['device_idle_ns']==2
    assert result['compute_union_ns']==10 and result['transfer_union_ns']==13 and result['compute_transfer_overlap_ns']==5
    assert sum(result['disjoint_cells_ns'].values())==20
    duplicate=worker.device_partition((0,20),[dict(start_ns=0,stop_ns=10,kind='compute')]*2)
    assert duplicate['compute_union_ns']==10 and duplicate['device_idle_ns']==10
    def invalid():worker.device_partition((0,20),[dict(start_ns=8,stop_ns=2,kind='compute')])
    try:invalid()
    except ValueError:pass
    else:raise AssertionError('Invalid interval accepted')
    labels=[]
    @contextmanager
    def record(label):labels.append(label);yield
    torch=NS(profiler=NS(record_function=record))
    owner=NS(operation=lambda value:value)
    old=owner.operation;registry=dict(rank=1,calls=[],restores=[])
    worker.scoped_call(registry,owner,'operation',torch,'descriptor_primitive',{'phase':'forward'})
    token=object();assert owner.operation(token) is token
    worker.restore(registry);assert owner.operation is old and registry['restored'] and len(labels)==1
    primary=RuntimeError('original callback failure');owner.operation=lambda:(_ for _ in ()).throw(primary)
    prior=owner.operation;registry=dict(rank=2,calls=[],restores=[])
    worker.scoped_call(registry,owner,'operation',torch,'descriptor_failure',{})
    try:
        with worker.observer_context(registry):owner.operation()
    except RuntimeError as error:assert error is primary
    assert owner.operation is prior and registry['restored']
    proof=dict(schema='fresh_combined_all_rank_profile_source_tools_v1',passed=True,source_only=True,
        default_off=True,dispatch_allowed=False,run_bound=False,framework_imports=0,GPU_calls=0,payload_reads=0,
        trace_reads=0,finite_runtime_reads=0,queue_calls=0,original_tensor_source_sha256=inverse['original_sha256'],
        transformed_source=inverse,actual_installed_activity_subset_parser=True,installed_Kineto_activity_tokens_pinned=True,
        disjoint_overlap_and_duplicate_conservation_checks=result,observer_return_primary_error_and_methods_restored=True,
        Ready_V4_full_context_factories_unchanged=True,
        read_pins={path:ref(path) for path in sorted(opened)},
        held_dependencies=['Explicit new diagnostic admission/controller and Runtime.complete row.profiled inversion',
            'Actual all-rank observer installation binding and main-entry/readiness proof',
            'Tiny admitted CUDA trace calibration proves user/GPU annotations and external correlation survive CPU-op filtering',
            'Hard native exporter/per-rank artifact quotas and exporter failure cleanup must be implemented before GPU'],
        qualification={name:False for name in ('fit','numerical','training_quality','performance','sustained_MFU')},
        resource_receipt=dict(CPU_affinity=[43],CUDA_VISIBLE_DEVICES='',math_threads=1,RAM_hard_bytes=4<<30,
            wall_hard_seconds=120,wall_seconds=time.perf_counter()-begin,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            source_metadata_open_logical_bytes=sum(opened.values())))
    target=HERE/(PREFIX+'proof-v1.json');assert not target.exists();target.write_text(json.dumps(proof,indent=2,sort_keys=True)+'\n')
    configuration=dict(schema='held_fresh_combined_all_rank_profile_source_plan_v1',default_off=True,dispatch_allowed=False,
        job_label='sft31_current_combined_route_profile_original6_resume_20261010_v1',source_proof=ref(target),
        actual_route=dict(worker=ref(worker.READY),PREP=ref(prep_path),checkpoint_identity=prep['checkpoint_identity'],
            checkpoint_mount_prerequisites=prep['checkpoint_mount_prerequisites'],original_tensor_source_sha256=inverse['original_sha256']),
        cohort=dict(productive_updates=6,original_batch_indices=list(range(6)),profiled_update=1,profiled_batch_index=0,
            all_rank_profile_ranks=list(range(6)),warm_reset_original=True,original_corpus=prep['original_corpus'],
            useful_FLOP_denominator_unchanged=True,source_GF_math_unchanged=True),
        node_identity=dict(physical_GPU_indices=list(range(6)),GPU_UUIDs=prep['GPU_UUIDs'],
            root_fresh_boot_and_device_lease_review_required=True,rank_card_model_driver_clock_temperature_record_required=True),
        collection=dict(CPU=worker.CPU_ACTIVITIES,CUDA=worker.CUDA_ACTIVITIES,record_shapes=False,profile_memory=False,
            with_stack=False,with_flops=False,with_modules=False,trace_only=True,acc_events=False,
            retained_whole_update=True,trace_cap_bytes_per_rank=worker.TRACE_CAP,
            profiler_artifact_cap_bytes_per_rank=worker.ARTIFACT_CAP,companion_cap_bytes_per_rank=worker.COMPANION_CAP,
            scalar_call_cap_per_rank=worker.CALL_CAP,new_CUDA_synchronizations=0,adaptive_cap_expansion=False),
        inherited_budget=prep['budget'],source_tools=dict(worker=ref(worker_path),design=ref(HERE/(PREFIX+'design-v1.md'))),
        runtime_ready=False,root_admission_pending=True,held_dependencies=proof['held_dependencies'],
        interpretation='Instrumented diagnostic only; no throughput/MFU gain comparison against unprofiled Ready V4. Device ROI partition uses all stream interval unions; CPU scope totals are attribution and never summed into device compute/transfer/idle.')
    path=HERE/(PREFIX+'preparation-v1.json');assert not path.exists();path.write_text(json.dumps(configuration,indent=2,sort_keys=True)+'\n')
    print(json.dumps(dict(passed=True,run_bound=False,proof=ref(target),preparation=ref(path),resources=proof['resource_receipt'])))


if __name__=='__main__':main()
