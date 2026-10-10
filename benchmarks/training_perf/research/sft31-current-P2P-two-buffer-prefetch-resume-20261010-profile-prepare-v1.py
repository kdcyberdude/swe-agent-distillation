"""Prepare held passive P2P profile or run narrow new source/scalar checks only."""
import argparse
import ast
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import resource
import sys
import time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
PREFIX = 'sft31-current-P2P-two-buffer-prefetch-resume-20261010-'
sys.path.insert(0, str(HERE))


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def pin(path):
    path = Path(path).resolve(); raw = path.read_bytes()
    if len(raw) > 16*2**20: raise ValueError('Source/metadata16MiB cap')
    return dict(path=str(path), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def build(runtime_ref=None, finite_execution_ref=None):
    worker = load(HERE / (PREFIX + 'profile-worker-v1.py'), 'held_profile_preparation_worker')
    controller = load(HERE / (PREFIX + 'profile-controller-v1.py'), 'held_profile_preparation_controller')
    earned = worker.read(worker.current.AP)
    source_map = dict(earned['source_sha256'])
    centered = worker.read(HERE / 'sft31-current-attention-centered-BF16-training-resume-20261010-profile-preparation-v1.json')
    for path, digest in centered['source_sha256'].items():
        if path in source_map and source_map[path] != digest: raise ValueError('Conflicting ancestry pin ' + path)
        source_map[path] = digest
    for suffix in ('profile-worker-v1.py', 'profile-controller-v1.py', 'profile-prepare-v1.py', 'profile-source-proof-v1.json', 'profile-guide-v1.md'):
        ref = pin(HERE / (PREFIX + suffix)); source_map[ref['path']] = ref['sha256']
    source_map[str(worker.ANCESTOR)] = pin(worker.ANCESTOR)['sha256']
    profile = dict(selected_rank=2, productive_update=1, total_productive_Adam_updates=1, complete_update=True,
        trace_cap_bytes=2**30, artifact_cap_bytes=2*2**30, companion_cap_bytes=8*2**20, owned_call_cap=16384,
        new_CUDA_synchronizations=0, optional_tensor_shape_memory_stack_flops_capture=False,
        previous_P2P_runtime=runtime_ref, previous_P2P_finite_execution=finite_execution_ref,
        finite_export_hashes_complete=False, root_review_of_finite_execution_required=True,
        manual_profile_counts=dict(forward=120, backward=60),
        whole_warm_reset_Adam1_counts=dict(owner_entries=240, frozen_input_VJPs=1400, raw_gathers=237,
            asynchronous_forward_gathers=118, synchronous_gathers=119, manual_regions=360, MLP_methods_restored=60),
        profiler_times_diagnostic=True, physical_wire_bandwidth=False)
    outer = worker.raw_outer_source(inspect.getsource(worker.original.run))
    main = worker.route_main_source(inspect.getsource(worker.original.load_prior().main))
    controller_body = controller.controller_source()
    plan = {**earned, 'schema':'held_forward_P2P_complete_Adam1_profile_rank2_v1',
        'prepared_utc':datetime.now(timezone.utc).isoformat(), 'default_off':True, 'dispatch_allowed':False,
        'job_label':'sft31_current_forward_P2P_two_buffer_prefetch_Adam1_profile_rank2_resume_20261010_v1',
        'decision':'Measure current/next raw NCCL overlap and exposed ready/Work/comm/retirement/byte-check joins during one complete productive rank2 update. Keep every existing join and native arithmetic.',
        'hold_reason':'Actual P2P runtime/source closure and observed finite execution evidence plus root review, real AP/MF admission and six exclusive leases required.',
        'scope':'Original warm/reset/batch0/genuineAdam1/P2P two-buffer forward-only route. Read-only profiler labels; no joins removed or numerical/quality/speed/sustained promotion.',
        'source_sha256':source_map, 'profile':profile,
        'worker_arguments_by_arm':{'candidate':earned['worker_arguments_by_arm']['candidate']+worker.PROFILE_ARGS},
        'resource_proposal':{**earned['resource_proposal'],'artifact_cap_GiB':2},
        'root_binding':{'AP_path':str(worker.AP),'MF_path':str(HERE/(PREFIX+'profile-queue-manifest-v1.json')),
            'source_closure':'AP=heldsource+PREP+rootreview; MF=APsources+AP',
            'root_finite_review_fields':['finite_execution_observed_passed','finite_execution_evidence']},
        'held_commands':{'controller':[str(worker.ROOT/'benchmarks/.venv/bin/python'),str(HERE/(PREFIX+'profile-controller-v1.py')),'--run','--plan',str(worker.AP),'--output','{output}']},
        'source_preparation_verification':{'worker_outer_source_sha256':hashlib.sha256(outer.encode()).hexdigest(),
            'worker_main_source_sha256':hashlib.sha256(main.encode()).hexdigest(),'controller_source_sha256':hashlib.sha256(controller_body.encode()).hexdigest(),
            'new_binding_path':str(worker.current.base.worker.worker.BINDING),
            'cleanup_provider':str(worker.BINDING),'framework_imports':0,'GPU_calls':0}}
    plan.pop('root_source_admission',None)
    future = dict(earned['future_queue_schema']);future.update(command=plan['held_commands']['controller'],label=plan['job_label'],decision=plan['decision'])
    plan['future_queue_schema'] = future
    return plan


def verify():
    started = time.monotonic(); checks = {}; refs = {}
    def check(name, value):
        if not value: raise AssertionError(name)
        checks[name] = True
    worker = load(HERE/(PREFIX+'profile-worker-v1.py'), 'actual_new_profile_worker_proof')
    controller = load(HERE/(PREFIX+'profile-controller-v1.py'), 'actual_new_profile_controller_proof')
    fixture = load(HERE/(PREFIX+'proof-v1.py'), 'retained_P2P_fixture_definitions_only')
    candidate = load(worker.current.CANDIDATE, 'actual_frozen_P2P_owner_for_profile')
    binding = load(worker.current.BINDING, 'actual_frozen_P2P_binding_for_profile')
    original = load(HERE/'sft31-current-packed-frozen-owner-resume-20261009-owner-v1.py', 'retained_owner_for_profile')
    ledger_path = HERE/'sft31-packed-layer-owner-full-v1-plan.json'; ledger = json.loads(ledger_path.read_bytes())
    check('exact_retained_scalar_shape_ledger',pin(ledger_path)['sha256']=='66d30c3938d5008e22e8ddc9813ead02988dd5ea03b88b842415ef80724737f6')
    owner, torch, dist, native, policy, entries, function, specs, states = fixture.fixture(candidate, original, ledger)
    binding_plan = dict(root_admitted=True,source_review_passed=True,activation_storage='gpu',rank_group=list(range(6)),new_group_timeout_seconds=120)
    plan = dict(phase='CPU_descriptor_only',checkpoint_identity=ledger['checkpoint_identity'],layer_sharded_binding=binding_plan,
                raw_resident={'cap_bytes_per_rank':candidate.CAP},two_buffer_prefetch={'raw_cap_bytes_per_rank':candidate.CAP})
    Scope = binding.make_scope_module(dist,binding_plan)['RawTrainingScope']
    scope=Scope(native,HERE,0,plan);scope.owner,scope.binding,scope.policy=owner,SimpleNamespace(entries=entries),policy
    scope.preload_all_raw()
    for phase in ('forward','backward'):
        scope.protocol.phase(phase,0,0)
        for layer in (range(60) if phase=='forward' else range(59,-1,-1)):policy.text_model.layers[layer].forward(None)
    labels=[]
    @contextmanager
    def record_function(label):
        labels.append(label);yield
    torch.profiler=SimpleNamespace(record_function=record_function)
    registry={'owned_originals':[]}
    originals={name:getattr(owner,name) for name in ('_issue','_retire_current','enter_layer','prefetch_next','check_current_bytes')}
    worker.install_prefetch_observers(registry,owner,torch)
    for phase in ('forward','backward'):
        scope.protocol.phase(phase,1,0)
        for layer in (range(60) if phase=='forward' else range(59,-1,-1)):policy.text_model.layers[layer].forward(None)
    counts=registry['prefetch_profile_calls']
    check('actual_annotated_method_steady_update_counts',counts==dict(_issue=118,_retire_current=118,enter_layer=120,prefetch_next=120,check_current_bytes=120))
    check('same237_gathers118async240visits',len(dist.calls)==237 and owner.async_started==owner.async_returned==118 and len(owner.visits)==240)
    expected_label_counts={'issuing_Work_wait':59,'producer_ready_record':118,'future_FSDP_comm_ready_fence':236,
                           'promotion_caller_ready_wait':118,'consumer_retirement_join':118}
    actual_label_counts={name:sum('SFT31/P2P/'+name+'/' in value for value in labels) for name in expected_label_counts}
    check('actual_ready_fence_join_annotation_counts',actual_label_counts==expected_label_counts)
    check('next_layer_async_issue_identity_visible',sum('/_issue/' in x and '/asyncTrue/' in x for x in labels)==59)
    for own,name,old,installed,descriptor,had in reversed(registry['owned_originals']):
        check('owned_hook_'+name,getattr(own,name) is installed)
        if had:setattr(own,name,old)
        else:delattr(own,name)
    check('all5_methods_restore',all(getattr(owner,name)==method for name,method in originals.items()))
    check('actual_new_namespace',worker._rank_run.__globals__['AP']==worker.AP and worker.queued_leases.__globals__ is worker._rank_run.__globals__ and worker._rank_run.__globals__['training_source'] is worker.training_source)
    check('actual_private_binding_and_secondary_provider',worker.current.base.worker.worker.BINDING==worker.current.BINDING and worker.load(worker.BINDING,'actual_cleanup_provider').retain_secondaries is not None)
    earned=worker.read(worker.current.AP)
    tensor_source=Path(earned['selected_worker_snapshot']).read_text()
    raw=worker.current.training_source(tensor_source,'candidate')
    profiled=worker.training_source(tensor_source,'candidate')
    # Full arithmetic/optimizer source inverse is enforced by the real retained factory.
    ast.parse(profiled); ast.parse(controller.controller_source())
    check('profile_complete_update_source_inverse',worker.validation_inverse(worker.helpers()['inverse_source'](profiled.replace('record_shapes=False,profile_memory=False,with_flops=False,with_stack=False)','record_shapes=args.profile_shapes)',1)))==raw)
    check('controller_exact_new_Adam1_and_artifact_inverse',controller.controller_source().count(PREFIX+'profile-worker-v1.py')==1 and 'verify_prefetch(active)' in controller.controller_source())
    check('no_framework_or_GPU',not any(n=='torch' or n.startswith(('torch.','triton','numpy','safetensors')) for n in sys.modules))
    check('CPU44_one_thread_bounded',os.sched_getaffinity(0)=={44} and os.environ.get('CUDA_VISIBLE_DEVICES')=='' and time.monotonic()-started<90)
    for p in (Path(__file__),worker.ENTRY,Path(controller.__file__),worker.ANCESTOR,worker.current.ENTRY,worker.current.BINDING,worker.current.CANDIDATE,ledger_path):
        refs[str(p)]=pin(p)
    return dict(schema='passive_P2P_profile_new_source_scalar_proof_v1',passed=True,checks=checks,checks_count=len(checks),
        actual_annotated_method_counts=counts,actual_ready_fence_annotation_counts=actual_label_counts,source_pins=refs,
        original_pipeline_proof_suite_replayed=False,retained_fixture_definitions_reused=True,
        framework_imports=0,GPU_calls=0,tensor_reference_trace_reads=0,wall_seconds=time.monotonic()-started,
        qualification={k:False for k in ('performance','quality','numerical','sustained600s','physical_wire_bandwidth')})


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--verify',action='store_true')
    parser.add_argument('--runtime',type=Path);parser.add_argument('--finite-execution',type=Path);args=parser.parse_args()
    if args.verify:
        out=HERE/(PREFIX+'profile-source-proof-v1.json')
        if out.exists():raise ValueError('Immutable existing proof')
        result=verify();out.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n');print(json.dumps({'proof':pin(out),'checks':result['checks_count']}))
    else:
        print(json.dumps(build(pin(args.runtime) if args.runtime else None,pin(args.finite_execution) if args.finite_execution else None),indent=2,sort_keys=True))


if __name__=='__main__':main()
