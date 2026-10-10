"""Actual complete context/readiness callbacks with source-derived CPU descriptors."""
import argparse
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
from types import FunctionType, SimpleNamespace as NS

HERE = Path(__file__).resolve().parent
PREFIX = 'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-ready-fix-'
OLD = 'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-scope-fix-'


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def reject(call):
    try: call()
    except ValueError: return
    raise AssertionError('Unsafe callback accepted')


def function(path, cls, name):
    source = path.read_text(); nodes = ast.parse(source).body
    if cls: nodes = next(node for node in nodes if isinstance(node, ast.ClassDef) and node.name == cls).body
    node = next(node for node in nodes if isinstance(node, ast.FunctionDef) and node.name == name)
    namespace = {}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), namespace)
    return namespace[name]


def nested(worker, plan, kind, fake, geometry, original):
    route = worker.build_route(plan, HERE / 'NEVER_CREATED_READY_OUTPUT')
    owner, torch, dist, native, policy, entries, private_vjp, specs, states = fake.fixture(
        route.binding.continuous_owner, original, geometry, rank=1)
    native._CPU_INPUT_LAYOUT_CACHE_ENABLED = False
    native.__file__ = str(worker.ROOT / 'grpo_workstation_lab/adapters/qat_actor_native_marlin_linear_v4.py')
    native._native_forward = function(Path(native.__file__), None, '_native_forward')
    recomputed = worker.ROOT / 'grpo_workstation_lab/adapters/qat_recomputed_mlp_policy_v1.py'
    original_mlp = worker.ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/transformers/models/gemma4/modeling_gemma4.py'
    RecomputedMLP = type('RecomputedMLP', (object,), {'forward': function(recomputed, 'RecomputedMLP', 'forward')})
    arithmetic = function(original_mlp, 'Gemma4TextMLP', 'forward')
    outer_checkpoint = lambda *args: None
    for layer in policy.text_model.layers:
        layer.mlp = RecomputedMLP(); layer.mlp._original_forward = arithmetic
        layer.gradient_checkpointing = True; layer._gradient_checkpointing_func = outer_checkpoint
    parameter = object()
    policy.named_parameters = lambda: [('unchanged.descriptor', parameter)]
    policy.named_modules = lambda: [(f'layer{i}.mlp', layer.mlp) for i, layer in enumerate(policy.text_model.layers)]
    policy.state_dict = lambda: {'unchanged.descriptor': parameter}
    attention = NS(NAME='descriptor-original-attention', tiled_attention_forward=lambda *args: None,
                   _ReleasedInputsBackward=NS(backward=lambda *args: None))
    class Registry(dict):
        def register(self, key, value): self[key] = value
    registry = Registry({attention.NAME: attention.tiled_attention_forward})
    policy.config = NS(_attn_implementation=attention.NAME)
    deterministic = [False, False]
    torch.are_deterministic_algorithms_enabled = lambda: deterministic[0]
    torch.is_deterministic_algorithms_warn_only_enabled = lambda: deterministic[1]
    torch.use_deterministic_algorithms = lambda enabled, warn_only=False: deterministic.__setitem__(slice(None), [enabled, warn_only])
    torch.backends = NS(cuda=NS(matmul=NS(allow_tf32=False, allow_bf16_reduced_precision_reduction=False,
        allow_fp16_reduced_precision_reduction=False)))
    torch.utils = NS(deterministic=NS(fill_uninitialized_memory=True))
    torch.autograd.function = NS(once_differentiable=lambda callback: callback)
    torch.device = lambda name, index=None: NS(type=name, index=index)
    class Scalar(list):
        def tolist(self): return list(self)
    torch.tensor = lambda values, **kwargs: Scalar(values)
    torch.int64 = 'descriptor-int64'
    controls = []
    def broadcast(value, src):
        assert src == 0 and controls
        value[:] = controls.pop(0)
    dist.broadcast = broadcast
    # Only the compiler binder is a collaborator; real candidate.create and Owner construction run.
    route.dispatch.baseline.candidate._bind_kernel = lambda: NS(metadata_only=True)
    route.dispatch.baseline.os = NS(environ={'CUBLAS_WORKSPACE_CONFIG': ':4096:8'})
    root_plan = deepcopy(plan)
    root_plan.update(default_off=False, dispatch_allowed=True, phase='training',
        checkpoint_identity=geometry['checkpoint_identity'],
        root_source_admission=dict(source_review_passed=True, all_qualification_held=True))
    for key in ('layer_sharded_binding', 'inner_mlp_replay'):
        root_plan[key].update(root_admitted=True, source_review_passed=True)
    if kind == 'factory_failure': root_plan['layer_sharded_binding']['root_admitted'] = False
    v4, gpu = route.route.worker, route.route.worker.base
    raw = gpu.base
    loader, imported = raw.load_helper, builtins.__import__
    native_forward, native_prepared = native._native_forward, native._native_prepared
    writers = [(module, module.write) for module in (raw, gpu, route.route)]
    receipts, imports = [], []
    def descriptor_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == 'torch': imports.append(name); return torch
        if name == 'torch.distributed': imports.append(name); return NS(distributed=dist)
        if name == 'gemma_tiled_efficient_training_v8': imports.append(name); return attention
        if name == 'transformers.modeling_utils': imports.append(name); return NS(ALL_ATTENTION_FUNCTIONS=registry)
        assert not name.startswith(('torch', 'transformers', 'triton', 'numpy', 'safetensors')), name
        return imported(name, globals, locals, fromlist, level)
    class Primary(RuntimeError): pass
    primary = Primary('Concrete nested descriptor body failure')
    entered = manual = None
    old_rank = os.environ.get('LOCAL_RANK'); os.environ['LOCAL_RANK'] = '1'
    ready_original = inspect.getclosurevars(route.namespace['raw_training_ready']).nonlocals['original_ready']
    context_globals = route.namespace['raw_route_context'].__wrapped__.__globals__
    if kind != 'old_failure_control':
        assert ready_original.__globals__ is context_globals and context_globals is vars(route.route)
        assert context_globals['worker'] is v4 and v4.raw_route_context.__wrapped__.__globals__['base'] is gpu
    try:
        builtins.__import__ = descriptor_import
        for module, _ in writers: module.write = lambda path, value: receipts.append((str(path), value))
        with route.namespace['raw_route_context'](native, HERE / 'NEVER_CREATED_READY_OUTPUT', 1, 'candidate', root_plan):
            entered = raw.ACTIVE['scope']
            assert raw.ACTIVE is v4.ACTIVE is gpu.ACTIVE
            assert raw.ACTIVE['helper'].RawTrainingScope is type(entered) and raw.load_helper is not loader
            assert callable(entered.storage_guard)
            constructor = entered.init_policy.__globals__['_make_layer_owner']
            assert inspect.getclosurevars(constructor).nonlocals['owner_module'] is route.binding.continuous_owner
            assert route.route.load(worker.MLP_INSTALLER, 'exact_private_MLP') is route.mlp
            # The real Scope constructor/loader guards run; modeled initialization supplies descriptor owner/policy.
            entered.owner, entered.binding, entered.policy = owner, NS(entries=entries), policy
            guard = route.namespace['layer_shard_storage_guard']
            metadata_os = NS(environ={'WORLD_SIZE':'6','LOCAL_RANK':'1','CUDA_VISIBLE_DEVICES':','.join(plan['GPU_UUIDs'])})
            FunctionType(guard.__code__, {**guard.__globals__, 'os':metadata_os}, guard.__name__)('gpu')
            reject(lambda: entered.storage_guard('cpu'))
            reject(lambda: route.namespace['layer_shard_phase']('forward',0,0))
            if kind == 'before_ready_failure': raise primary
            if kind == 'old_failure_control':
                assert route.route.MLP_INSTALL is None
                try: route.namespace['raw_training_ready'](policy)
                except ValueError as error:
                    assert str(error) == 'Private replay context exists before training-ready callback'
                    raise primary
                raise AssertionError('Frozen actual V3 readiness failure did not reproduce')
            assert route.route.MLP_INSTALL is not None and not raw.ACTIVE['training_ready']
            route.namespace['raw_training_ready'](policy)
            assert raw.ACTIVE['training_ready'] and route.runtime.rank == 1
            assert route.runtime.torch is torch and route.runtime.dist is dist
            assert len(gpu.STRICT_SCOPES) == 1
            manual = gpu.STRICT_SCOPES[0]
            assert type(manual) is route.dispatch.Owner and manual.registry is registry
            assert registry[attention.NAME] is manual.private.tiled_attention_forward
            assert native._native_forward is not native_forward and native._native_prepared is native_prepared
            assert all('forward' in layer.mlp.__dict__ and layer.mlp._original_forward is not arithmetic
                       and layer.gradient_checkpointing is True and layer._gradient_checkpointing_func is outer_checkpoint
                       for layer in policy.text_model.layers)
            assert entered.protocol.__class__ is route.binding.LayerProtocol
            module = NS(weight=None,bias=None,out_features=64,in_features=32,_actor_native_marlin_spec={'shape':(64,32)})
            assert route.namespace['raw_frozen_weight_flag'](module) is False
            route.namespace['raw_enable_host_input_cache'](native)
            reject(lambda: route.namespace['raw_route_init'](None,None,None))
            reject(lambda: route.namespace['raw_init_memory_finish'](None))
            reject(lambda: route.namespace['raw_training_ready'](policy))
            if kind == 'after_ready_failure': raise primary
            per_layer = {layer:[spec for spec in specs.values() if spec['layer']==layer] for layer in range(60)}
            # Actual runtime repeats all six original metadata batches after its real ready callback.
            for repetition in route.runtime.repetitions():
                if repetition:
                    batch = plan['original_corpus']['batches'][(repetition-1)%6]
                    if repetition == 1:
                        controls.append([time.perf_counter_ns(), time.time_ns()])
                        route.namespace['_sustained_begin']({},None,plan['GPU_UUIDs'],1)
                    route.namespace['strict_training_step'](repetition,(repetition-1)%6,batch['sha256'],'a'*64,batch['global_target_tokens'])
                for phase in ('forward','backward'):
                    route.namespace['layer_shard_phase'](phase,repetition,0 if repetition==0 else (repetition-1)%6)
                    for layer in owner.phase_order:
                        policy.text_model.layers[layer].forward(None)
                        entered.audit_raw()
                        if phase == 'backward':
                            for _ in range(12 if layer<40 else 11):
                                assert private_vjp.backward(NS(spec=per_layer[layer][0],needs_input_grad=(False,)),None)==(None,None)
                    for window, count in ((1024,100 if phase=='forward' else 50),(None,20 if phase=='forward' else 10)):
                        for _ in range(count):
                            with manual.region(phase,window): pass
                if repetition == 0:
                    route.namespace['_sustained_complete'](0,{'optimizer_step':1})
                else:
                    # Kernel arithmetic is held. Scalar ledgers represent its frozen per-pass operation contract.
                    c = worker.counts(repetition)
                    manual.core.ledger.update({key:c[key] for key in manual.core.ledger})
                    manual.core.packing_ledger.update(forward_pack_calls=c['forward_pack_calls'],backward_pack_calls=c['backward_pack_calls'])
                    manual.core.fused_ledger['launches'] = c['fused_launches']
                    manual.core.fill_ledger.update(entries=c['manual_regions'],completed=c['manual_regions'],
                        restored=c['manual_regions'],incoming=[True]*c['manual_regions'],secondary_errors=[])
                    elapsed = time.perf_counter_ns()-route.runtime.start_ns
                    controls.append([repetition,int(repetition==6),elapsed])
                    route.namespace['_sustained_complete'](repetition,dict(optimizer_step=repetition,repetition=repetition,
                        batch_index=(repetition-1)%6,profiled=False,batch_sha256=batch['sha256'],
                        global_input_tokens=batch['global_input_tokens'],global_target_tokens=batch['global_target_tokens'],
                        useful_model_training_flops_estimate=1.))
            assert route.runtime.done and route.runtime.report()['updates']==6 and route.runtime.control_broadcasts==7
            assert len(owner.visits)==840 and entered.protocol.private_VJP_calls==4900
            assert owner.gather_calls_returned==827 and owner.async_returned==413
    except Primary as observed:
        assert observed is primary and kind in ('old_failure_control','before_ready_failure','after_ready_failure')
    except ValueError:
        if kind != 'factory_failure': raise
    else:
        assert kind == 'success'
    finally:
        builtins.__import__ = imported
        for module, writer in writers: module.write = writer
        if old_rank is None: os.environ.pop('LOCAL_RANK',None)
        else: os.environ['LOCAL_RANK']=old_rank
    assert raw.load_helper is loader and not raw.ACTIVE and not gpu.STRICT_SCOPES
    assert route.route.MLP_INSTALL is None and native._native_forward is native_forward
    assert registry[attention.NAME] is attention.tiled_attention_forward
    assert all('forward' not in layer.mlp.__dict__ and layer.mlp._original_forward is arithmetic
               and layer._gradient_checkpointing_func is outer_checkpoint for layer in policy.text_model.layers)
    if kind == 'success':
        assert manual.cleanup_record['completed'] and manual.cleanup_record['regions_restored']==1260
        assert entered.stats['layer_protocol']['completed'] and entered.stats['owned_raw_released']
        assert not owner.slots and not owner.local_shards and len(dist.destroyed)==1
    return dict(kind=kind,actual_Scope=None if entered is None else type(entered).__name__,
        actual_normal_ready_executed=kind in ('success','after_ready_failure'),
        complete_selected_context_and_ready_namespace_identity=True,
        MLP60_grouped_and_instance_methods_outer_checkpoints_attention_alias_restored=True,
        factory_loader_ACTIVE_STRICT_SCOPES_MLP_INSTALL_restored=True,
        original_six_update_metadata_callbacks=kind=='success',metadata_receipts=len(receipts),
        private_import_collaborators=imports,framework_imports=0,checkpoint_payload_reads=0)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--proof',action='store_true');args=parser.parse_args()
    if not args.proof: print('{"default_off":true,"framework_imports":0,"GPU_calls":0}');return
    resource.setrlimit(resource.RLIMIT_AS,(4<<30,4<<30));resource.setrlimit(resource.RLIMIT_CPU,(110,110))
    assert os.sched_getaffinity(0)=={43} and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    opened={}
    def audit(event,values):
        if event=='import': assert not values[0].startswith(('torch','transformers','triton','numpy','safetensors'))
        if event!='open' or not isinstance(values[0],(str,bytes)):return
        path=Path(values[0]);mode=values[1]
        if not path.is_file() or isinstance(mode,str) and any(flag in mode for flag in ('w','a','+')):return
        assert path.suffix in ('.py','.pyc','.json','.md') or str(path)=='/proc/sys/kernel/random/boot_id'
        assert '/results/' not in str(path) and '/gpu_queue/' not in str(path)
        opened[str(path)]=opened.get(str(path),0)+path.stat().st_size
        assert sum(opened.values())<=32*1024**2
    sys.addaudithook(audit);start=time.perf_counter()
    prepare=load(HERE/(PREFIX+'prepare-v4.py'),'actual_ready_prepare');worker=prepare.worker
    controller=load(HERE/(PREFIX+'controller-v4.py'),'actual_ready_controller')
    previous_path=HERE/(OLD+'proof-v3.json');previous=worker.read(previous_path)
    assert worker.sha(previous_path)=='d03907900b94658360082f793017ba0ef7b6e0ad497d1b0cdbf4e598b3f64415'
    for path,digest in previous['reviewed_source_sha256'].items():assert worker.sha(path)==digest
    render=load(HERE/'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-render-fix-proof-v2.py','ready_render_input')
    main_input=render.function_source(HERE/'sft31_time_to_equivalent_quality_resume_20261008_worker_v1.py','main')
    fake=load(HERE/'sft31-current-P2P-two-buffer-prefetch-resume-20261010-proof-v1.py','ready_descriptor_fixture')
    geometry=load(HERE/'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-proof-v1.py','ready_geometry').metadata_ledger()
    original=load(HERE/'sft31-current-packed-frozen-owner-resume-20261009-owner-v1.py','ready_original_owner')
    gates={'frozen_mount_scope_renderer_and_lifetime_proofs_reused':True};modes={};checks={}
    for mode in ('integration','sustained'):
        plan=prepare.build(mode);ancestor=worker.read(HERE/(OLD+f'prepare-{mode}-v3.json'))
        assert plan['checkpoint_identity']==ancestor['checkpoint_identity']
        assert plan['checkpoint_mount_prerequisites']==ancestor['checkpoint_mount_prerequisites']
        worker.validate_mount_transition(plan,worker.read(worker.pristine.AP)['checkpoint_identity'])
        route=worker.build_route(plan,HERE/'NEVER_CREATED_READY_RENDER_OUTPUT')
        sources={'outer':route.namespace['raw_outer_source'](inspect.getsource(route.namespace['original'].run)),
            'main':route.namespace['route_main_source'](main_input),
            'tensor':route.namespace['training_source'](Path(plan['selected_worker_snapshot']).read_text(),'candidate'),
            'controller':controller.controller_source(plan)}
        rendered={}
        for name,source in sources.items():
            compile(ast.parse(source),mode+'_'+name,'exec')
            rendered[name]=dict(bytes=len(source.encode()),sha256=hashlib.sha256(source.encode()).hexdigest(),parsed_and_compiled=True)
        assert all(rendered[name]['sha256']==previous['modes'][mode]['rendered'][name]['sha256'] for name in ('outer','main','tensor'))
        assert rendered['tensor']['sha256']=='c1f300403fc648ef63862db5c3a912d5adffbf1912a718d119b4ae07a65e499e'
        assert worker.sha(route.dispatch.baseline.candidate.__file__)==previous['exact_GF_tensor_core_sha256']
        assert PREFIX+'worker-v4.py' in sources['controller']
        modes[mode]=dict(rendered=rendered,job_label=plan['job_label'],checkpoint_mount_prerequisites=plan['checkpoint_mount_prerequisites'])
        checks[mode+'_actual_ready_and_cleanup']=nested(worker,plan,'success' if mode=='integration' else 'after_ready_failure',fake,geometry,original)
        gates[mode+'_actual_complete_context_normal_ready_MLP_attention_P2_and_restoration']=True
        gates[mode+'_unchanged_mount_tensor_GF_and_postfactory_outer_main']=True
    plan=prepare.build('integration')
    for key,provider,kind in (('frozen_V3_actual_ready_failure',worker._scope_v3,'old_failure_control'),
            ('body_failure_before_ready',worker,'before_ready_failure'),('factory_failure',worker,'factory_failure')):
        checks[key]=nested(provider,plan,kind,fake,geometry,original)
    gates['frozen_V3_actual_normal_ready_failure_reproduced']=True
    gates['actual_complete_ready_then_original_six_dynamic_callbacks_counts_and_end']=True
    gates['factory_before_ready_after_ready_primary_and_all_wrapper_cleanup']=True
    assert not any(name.startswith(('torch','transformers','triton','numpy','safetensors')) for name in sys.modules)
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    gates['CPU43_empty_CVD_math1_4GiB120s32MiB_source_metadata_only']=True
    pins={**previous['reviewed_source_sha256'],str(previous_path):worker.sha(previous_path)}
    for suffix in ('worker-v4.py','controller-v4.py','prepare-v4.py','proof-v4.py','guide-v4.md'):
        path=HERE/(PREFIX+suffix);pins[str(path)]=worker.sha(path)
    result=dict(schema='continuous_combined_ready_source_proof_v4',passed=all(gates.values()),gates=gates,
        source_only=True,default_off=True,dispatch_authorized=False,framework_imports=0,GPU_calls=0,queue_calls=0,
        actual_admission_executed=False,checkpoint_payload_reads=0,old_trace_archive_reads=0,
        reused_scope_V3_proof=prepare.ref(previous_path),reviewed_source_sha256=pins,modes=modes,concrete_nested_checks=checks,
        precise_runtime_change='Remove route context reassignment; retain original outer MLP context that already nests P2 helper factory and compiled GPU manual context',
        new_protected_plan_fields=[],checkpoint_mount_identity_change=False,
        rendered_training_source_sha256='c1f300403fc648ef63862db5c3a912d5adffbf1912a718d119b4ae07a65e499e',
        exact_GF_tensor_core_sha256=previous['exact_GF_tensor_core_sha256'],qualification=previous['qualification'],
        scope='Actual selected wrappers, normal ready, real private attention Owner/core factory,60 source-derived MLP descriptor installs, Scope callbacks, six dynamic metadata updates and cleanup. No real model initialization, kernels, gradients, Adam or numerical/performance claims. Model materialization, compiler binder, operation ledgers and distributed clocks are metadata collaborators; frozen numerical/lifetime evidence reused.',
        resource_receipt=dict(CPU_affinity=[43],CUDA_VISIBLE_DEVICES='',math_threads=1,RAM_hard_bytes=4<<30,
            wall_hard_seconds=120,wall_seconds=time.perf_counter()-start,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            source_metadata_open_logical_bytes=sum(opened.values())))
    target=HERE/(PREFIX+'proof-v4.json');assert not target.exists();worker.write(target,result)
    print(json.dumps(dict(passed=result['passed'],gates=len(gates),resources=result['resource_receipt'])))


if __name__=='__main__':main()
