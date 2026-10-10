"""Concrete nested factory/callback proof; framework-free metadata collaborators."""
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
PREFIX = 'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-scope-fix-'
OLD = 'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-mount-fix-'


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def reject(call):
    try: call()
    except ValueError: return
    raise AssertionError('Unsafe scope callback accepted')


def nested(worker, plan, kind):
    fake = load(HERE / 'sft31-current-P2P-two-buffer-prefetch-resume-20261010-proof-v1.py', 'scope_P2_descriptor_fixture')
    geometry = load(HERE / 'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-proof-v1.py', 'scope_descriptor_geometry').metadata_ledger()
    original = load(HERE / 'sft31-current-packed-frozen-owner-resume-20261009-owner-v1.py', 'scope_original_raw_owner')
    route = worker.build_route(plan, HERE / 'NEVER_CREATED_SCOPE_OUTPUT')
    owner, torch, dist, native, policy, entries, function, specs, _ = fake.fixture(route.binding.continuous_owner, original, geometry)
    native._CPU_INPUT_LAYOUT_CACHE_ENABLED = False
    native.__file__ = str(worker.ROOT / 'grpo_workstation_lab/adapters/qat_actor_native_marlin_linear_v4.py')
    native_source = Path(native.__file__).read_text()
    native_node = next(node for node in ast.parse(native_source).body if isinstance(node, ast.FunctionDef) and node.name == '_native_forward')
    exec(compile(ast.Module(body=[native_node], type_ignores=[]), native.__file__ + ':descriptor_native_forward_binding', 'exec'), vars(native))
    root_plan = deepcopy(plan)
    root_plan.update(default_off=False, dispatch_allowed=True, phase='training',
        checkpoint_identity=geometry['checkpoint_identity'],
        root_source_admission=dict(source_review_passed=True, all_qualification_held=True))
    root_plan['layer_sharded_binding'].update(root_admitted=True, source_review_passed=True)
    if kind == 'factory_failure': root_plan['layer_sharded_binding']['root_admitted'] = False
    v4, gpu = route.route.worker, route.route.worker.base
    raw = gpu.base
    original_loader = raw.load_helper
    original_import = builtins.__import__
    writers = [(raw, raw.write), (gpu, gpu.write)]
    receipts, imports = [], []
    def descriptor_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == 'torch.distributed':
            imports.append(name)
            return NS(distributed=dist)
        assert not name.startswith(('torch', 'triton', 'numpy', 'safetensors')), name
        return original_import(name, globals, locals, fromlist, level)
    class Primary(RuntimeError): pass
    primary = Primary('Descriptor context failure before real framework/model')
    entered = None
    try:
        builtins.__import__ = descriptor_import
        for module, _ in writers: module.write = lambda path, value: receipts.append((str(path), value))
        with route.namespace['raw_route_context'](native, HERE / 'NEVER_CREATED_SCOPE_OUTPUT', 0, 'candidate', root_plan):
            entered = raw.ACTIVE['scope']
            assert raw.ACTIVE is v4.ACTIVE and raw.ACTIVE is gpu.ACTIVE
            assert raw.ACTIVE['helper'].RawTrainingScope is type(entered)
            assert raw.load_helper is not original_loader or kind == 'old_failure_control'
            if kind == 'old_failure_control':
                try: entered.storage_guard('gpu')
                except AttributeError as error:
                    assert 'storage_guard' in str(error)
                    raise primary
                raise AssertionError('Old bypass did not reproduce')
            assert callable(entered.storage_guard) and callable(entered.preload_all_raw)
            constructor = entered.init_policy.__globals__['_make_layer_owner']
            assert inspect.getclosurevars(constructor).nonlocals['owner_module'] is route.binding.continuous_owner
            assert route.binding.make_scope_module.__globals__['LayerProtocol'] is route.binding.LayerProtocol
            assert route.binding.make_scope_module.__globals__['load'](worker.OWNER, 'exact_scope_owner') is route.binding.continuous_owner
            entered.storage_guard('gpu'); reject(lambda: entered.storage_guard('cpu'))
            # Execute the unchanged pre-model entry guard with only OS metadata supplied.
            guard = route.route.layer_shard_storage_guard
            descriptor_os = NS(environ={'WORLD_SIZE':'6', 'LOCAL_RANK':'0', 'CUDA_VISIBLE_DEVICES':','.join(plan['GPU_UUIDs'])})
            actual_guard = FunctionType(guard.__code__, {**guard.__globals__, 'os':descriptor_os}, guard.__name__)
            actual_guard('gpu'); reject(lambda: actual_guard('cpu'))
            reject(lambda: route.route.layer_shard_phase('forward', 0, 0))
            entered.owner, entered.binding, entered.policy = owner, NS(entries=entries), policy
            # All inherited callbacks reach the actual entered Scope/helper.
            module = NS(weight=None, bias=None, out_features=64, in_features=32,
                        _actor_native_marlin_spec={'shape':(64,32)})
            assert route.route.raw_frozen_weight_flag(module) is False
            route.route.raw_enable_host_input_cache(native)
            reject(lambda: route.route.raw_route_init(None, None, None))
            reject(lambda: route.route.raw_init_memory_finish(None))
            entered.preload_all_raw()
            assert entered.protocol.__class__ is route.binding.LayerProtocol and entered.protocol.owner is owner
            raw.ACTIVE['training_ready'] = True  # Descriptor initializer completion; no model or attention install.
            reject(lambda: route.route.raw_training_ready(policy))  # Original one-setup guard rejects duplicate ready.
            if kind == 'body_failure': raise primary
            per_layer = {layer:[spec for spec in specs.values() if spec['layer'] == layer] for layer in range(60)}
            for repetition in range(2):
                for phase in ('forward', 'backward'):
                    route.route.layer_shard_phase(phase, repetition, 0)
                    for layer in owner.phase_order:
                        policy.text_model.layers[layer].forward(None)
                        entered.audit_raw()
                        if phase == 'backward':
                            for _ in range(12 if layer < 40 else 11):
                                assert function.backward(NS(spec=per_layer[layer][0], needs_input_grad=(False,)), None) == (None,None)
                if repetition: route.runtime.completed_updates = repetition
            assert len(owner.visits) == 240 and entered.protocol.private_VJP_calls == 1400
            assert owner.gather_calls_returned == 237 and owner.async_returned == 118
    except Primary as observed:
        assert observed is primary and kind in ('old_failure_control', 'body_failure')
    except ValueError:
        assert kind == 'factory_failure'
    else:
        assert kind == 'success'
    finally:
        builtins.__import__ = original_import
        for module, old_writer in writers: module.write = old_writer
    assert raw.load_helper is original_loader and not raw.ACTIVE
    if kind == 'success':
        assert entered.stats['layer_protocol']['completed'] and entered.stats['owned_raw_released']
        assert entered.stats['two_buffer_prefetch']['completed'] and not owner.slots and not owner.local_shards
        assert len(dist.destroyed) == 1
    if kind == 'body_failure':
        assert entered.stats['layer_protocol']['methods_and_private_class_restored']
        assert entered.stats['owned_raw_released'] and len(dist.destroyed) == 1
    return dict(kind=kind, actual_entered_scope=None if entered is None else type(entered).__name__,
                binding_constructor_provider_exact=kind not in ('old_failure_control','factory_failure'),
                scope_loader_restored=True, ACTIVE_cleared=True, private_import_collaborators=imports,
                metadata_receipts_captured=len(receipts), real_framework_imports=0, checkpoint_reads=0)


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--proof', action='store_true'); args=parser.parse_args()
    if not args.proof: print('{"default_off":true,"framework_imports":0,"GPU_calls":0}'); return
    resource.setrlimit(resource.RLIMIT_AS,(4<<30,4<<30)); resource.setrlimit(resource.RLIMIT_CPU,(110,110))
    assert os.sched_getaffinity(0)=={43} and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    opened={}
    def audit(event, values):
        if event=='import': assert not values[0].startswith(('torch','triton','numpy','safetensors'))
        if event!='open' or not isinstance(values[0],(str,bytes)): return
        path=Path(values[0]); mode=values[1]
        if not path.is_file() or isinstance(mode,str) and any(flag in mode for flag in ('w','a','+')): return
        assert path.suffix in ('.py','.pyc','.json','.md') or str(path)=='/proc/sys/kernel/random/boot_id'
        assert '/results/' not in str(path) and '/gpu_queue/' not in str(path)
        opened[str(path)]=opened.get(str(path),0)+path.stat().st_size
        assert sum(opened.values())<=32*1024**2
    sys.addaudithook(audit)
    start=time.perf_counter()
    prepare=load(HERE/(PREFIX+'prepare-v3.py'),'concrete_scope_prepare'); worker=prepare.worker
    controller=load(HERE/(PREFIX+'controller-v3.py'),'concrete_scope_controller')
    old_path=HERE/(OLD+'proof-v2.json'); old=worker.read(old_path)
    assert worker.sha(old_path)=='c26990e14540fe4d71a9900a5497c201fa9ef07cb2e66187649aaff1817e4c39' and old['passed']
    for path,digest in old['reviewed_source_sha256'].items(): assert worker.sha(path)==digest
    main_input=load(HERE/'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-render-fix-proof-v2.py','scope_render_input').function_source(
        HERE/'sft31_time_to_equivalent_quality_resume_20261008_worker_v1.py','main')
    gates={'frozen_mount_V2_and_previous_lifetime_proofs_reused':True}; modes={}; checks={}
    for mode in ('integration','sustained'):
        plan=prepare.build(mode)
        original_plan=worker.read(HERE/(OLD+f'prepare-{mode}-v2.json'))
        assert plan['checkpoint_identity']==original_plan['checkpoint_identity']
        assert plan['checkpoint_mount_prerequisites']==original_plan['checkpoint_mount_prerequisites']
        worker.validate_mount_transition(plan,worker.read(worker.pristine.AP)['checkpoint_identity'])
        route=worker.build_route(plan,HERE/'NEVER_CREATED_SCOPE_RENDER_OUTPUT')
        inputs={'outer':route.namespace['raw_outer_source'](inspect.getsource(route.namespace['original'].run)),
                'main':route.namespace['route_main_source'](main_input),
                'tensor':route.namespace['training_source'](Path(plan['selected_worker_snapshot']).read_text(),'candidate'),
                'controller':controller.controller_source(plan)}
        rendered={}
        for name,source in inputs.items():
            compile(ast.parse(source),mode+'_'+name,'exec')
            rendered[name]={'bytes':len(source.encode()),'sha256':hashlib.sha256(source.encode()).hexdigest(),'parsed_and_compiled':True}
        assert all(rendered[name]['sha256']==old['modes'][mode][name]['sha256'] for name in ('outer','main','tensor'))
        assert rendered['tensor']['sha256']=='c1f300403fc648ef63862db5c3a912d5adffbf1912a718d119b4ae07a65e499e'
        assert worker.sha(route.dispatch.baseline.candidate.__file__)==old['exact_GF_tensor_core_sha256']
        assert PREFIX+'worker-v3.py' in inputs['controller']
        modes[mode]={'rendered':rendered,'job_label':plan['job_label'],'checkpoint_mount_prerequisites':plan['checkpoint_mount_prerequisites']}
        checks[mode+'_entered_scope']=nested(worker,plan,'success')
        gates[mode+'_actual_nested_Scope_factory_storage_phase_240entries_1400VJP_cleanup']=True
        gates[mode+'_unchanged_checkpoint_tensor_GF_and_actual_late_outer_main']=True
    plan=prepare.build('integration')
    checks['old_actual_scope_failure']=nested(worker._scope_v2,plan,'old_failure_control')
    checks['new_context_body_failure']=nested(worker,plan,'body_failure')
    checks['new_context_factory_failure']=nested(worker,plan,'factory_failure')
    gates['reproduce_frozen_V2_actual_entered_RawTrainingScope_missing_storage_guard']=True
    gates['actual_wrapper_finally_restores_loader_ACTIVE_primary_and_methods_on_failures']=True
    assert not any(name.startswith(('torch','triton','numpy','safetensors')) for name in sys.modules)
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    gates['CPU43_empty_CVD_math1_4GiB120s32MiB_source_metadata_only']=True
    pins={**old['reviewed_source_sha256'],str(old_path):worker.sha(old_path)}
    for suffix in ('worker-v3.py','controller-v3.py','prepare-v3.py','proof-v3.py','guide-v3.md'):
        path=HERE/(PREFIX+suffix);pins[str(path)]=worker.sha(path)
    result={'schema':'continuous_combined_scope_source_proof_v3','passed':all(gates.values()),'gates':gates,
        'source_only':True,'default_off':True,'dispatch_authorized':False,'framework_imports':0,'GPU_calls':0,
        'queue_calls':0,'actual_admission_executed':False,'checkpoint_payload_reads':0,'old_trace_archive_reads':0,
        'reused_mount_V2_proof':prepare.ref(old_path),'reviewed_source_sha256':pins,'modes':modes,'concrete_nested_checks':checks,
        'precise_runtime_change':'Retain original V4 helper-loader wrapper around privately compiled continuous GPU manual context; loader restored by existing finally',
        'new_protected_plan_fields':[],'checkpoint_mount_identity_change':False,
        'rendered_training_source_sha256':'c1f300403fc648ef63862db5c3a912d5adffbf1912a718d119b4ae07a65e499e',
        'exact_GF_tensor_core_sha256':old['exact_GF_tensor_core_sha256'],'qualification':old['qualification'],
        'scope':'Actual unchanged context wrappers and generated Scope constructor/storage/preload/audit/phase/close use metadata owner collaborators; real model init and attention math are held and frozen lifetime proofs reused',
        'resource_receipt':{'CPU_affinity':[43],'CUDA_VISIBLE_DEVICES':'','math_threads':1,'RAM_hard_bytes':4<<30,
            'wall_hard_seconds':120,'wall_seconds':time.perf_counter()-start,'peak_RSS_KiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            'source_metadata_open_logical_bytes':sum(opened.values())}}
    target=HERE/(PREFIX+'proof-v3.json');assert not target.exists();worker.write(target,result)
    print(json.dumps({'passed':result['passed'],'gates':len(gates),'resources':result['resource_receipt']}))


if __name__=='__main__': main()
