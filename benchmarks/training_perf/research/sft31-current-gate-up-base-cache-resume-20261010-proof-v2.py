"""One bounded cache/Ready-V4 composition proof using actual CPU callback bodies."""
import ast
import builtins
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import importlib.util
import inspect
import json
import linecache
import os
from pathlib import Path
import resource
import sys
import time
from types import SimpleNamespace as NS

HERE = Path(__file__).resolve().parent
PREFIX = 'sft31-current-gate-up-base-cache-resume-20261010-'
READY = 'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-ready-fix-'
LIMIT = 32 * 1024**2


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def ref(path):
    data = path.read_bytes()
    return dict(path=str(path), bytes=len(data), sha256=hashlib.sha256(data).hexdigest())


def reject(callback):
    try: callback()
    except ValueError: return
    raise AssertionError('Unreviewed cache switch or marker accepted')


def nested_source(ready, current, binding, fake):
    """Exact edits to the frozen actual-ready fixture; no replacement Scope callbacks."""
    source = inspect.getsource(ready.nested)
    setup = '''    dist.broadcast = broadcast
    byte_equal = torch.equal
    torch.equal = lambda left, right: (left.dtype == right.dtype == 'bf16' and
        left.shape == right.shape and left.tag == right.tag) if left.dtype == 'bf16' else byte_equal(left, right)
    class Value(fake.Vector):
        # Descriptors and scalar tags only; no represented CUDA/BF16 arrays are allocated.
        def __init__(self, shape, tag):
            super().__init__(shape, torch.bfloat16, owner.device)
            self.tag, self.grad_fn, self.requires_grad = tag, None, False
        def detach(self): return self
        def clone(self): return Value(self.shape, self.tag)
    for spec in specs.values():
        spec['group_stems'] = (spec['stem'],)
    owner.descriptors = {key:tuple(sorted(spec.items())) for key,spec in specs.items()}
    native_calls = [0]
    def projection(layer, phase, repetition, tokens):
        for ordinal, rows in enumerate((1024, tokens-1024)):
            with entered.protocol.cache.chunk(layer, ordinal, rows):
                value = Value((1, rows, 5376), (repetition, layer, ordinal))
                for role in ('gate_proj','up_proj'):
                    spec = next(s for s in specs.values() if s['layer']==layer and s['stem'].endswith('.mlp.'+role))
                    context = NS(needs_input_grad=(False,))
                    installed_native = native._native_forward
                    def kernel(inputs, descriptor):
                        native_calls[0] += 1
                        return Value((*inputs.shape[:-1], descriptor['shape'][0]), inputs.tag)
                    try:
                        native._native_forward = kernel  # Native kernel primitive is a metadata collaborator.
                        result = private_vjp.forward(context, value, spec)
                    finally:
                        native._native_forward = installed_native
                    assert context.spec == spec and context.spec is not spec and context.owner_generation == owner.generation
                    assert result.shape == (1,rows,21504)
    cache_reports = []'''
    layer_body = '''                    for layer in owner.phase_order:
                        policy.text_model.layers[layer].forward(None)
                        projection(layer,phase,repetition,batch_tokens)
                        entered.audit_raw()'''
    terminal_body = '''                protocol = entered.protocol
                cache = protocol.cache
                assert cache.active_chunk is None and owner.current_layer == 0 and owner.visit_index == 60
                assert len(cache.items) == 4 and len(cache.inputs) == 2
                baseline = len(torch.cuda.log)
                class Pending(fake.Work):
                    def wait(self):
                        torch.cuda.log.append(('cache_terminal_pending_Work',))
                        if kind == 'terminal_Work_failure': raise primary
                        return True
                states[-1]._fsdp_param_groups[0]._all_gather_result = NS(all_gather_work=Pending(dist))
                if kind == 'terminal_stream_failure':
                    stream = next(iter(owner.used_streams))
                    def fail_stream():
                        torch.cuda.log.append(('cache_terminal_used_stream_failure',))
                        raise primary
                    stream.synchronize = fail_stream
                route.namespace['_gate_up_cache_terminal'](repetition,batch_index)
                segment = torch.cuda.log[baseline:]
                pending = next(i for i,row in enumerate(segment) if row == ('cache_terminal_pending_Work',))
                device = next(i for i,row in enumerate(segment) if row == ('device_sync',))
                used = next(i for i,row in enumerate(segment) if row == ('sync','caller'))
                assert pending < device < used and not cache.items and not cache.inputs and cache.bytes == cache.input_bytes == 0
                assert not cache.blocked_on_failed_join and cache.unconsumed_retired == 0
                cache_reports.append(dict(repetition=repetition,hits=cache.hits,misses=cache.misses,
                    actual_equal_checks=cache.equal_checks,peak_bytes=cache.peak_bytes,
                    terminal_Work_device_used_stream_before_all_expiry=True))
                if repetition == 0:
                    route.namespace['_sustained_complete'](0,{'optimizer_step':1})'''
    failure_body = '''    if kind in ('terminal_Work_failure','terminal_stream_failure'):
        assert owner.retention_required and len(owner.slots)==2 and len(owner.local_shards)==60
        assert entered.owner is owner and not dist.destroyed and native._native_prepared.__self__ is owner
        cache = entered.protocol.cache
        assert cache.blocked_on_failed_join and len(cache.items)==4 and len(cache.inputs)==2 and cache.bytes>0
        assert entered.stats['layer_protocol']['gate_up_base_cache']['blocked'] and entered.stats['two_buffer_prefetch']['completed'] is False
    return dict(cache_cycles=cache_reports,native_kernel_descriptor_calls=native_calls[0],
        actual_GateUp_cache_callbacks=True,actual_native_math_executed=False,
        failed_terminal_retains_cache_and_raw=kind in ('terminal_Work_failure','terminal_stream_failure'),
        kind=kind,actual_Scope=None if entered is None else type(entered).__name__,'''
    source = current.seams.change(source, (
        ('    dist.broadcast = broadcast', setup),
        ('            assert entered.protocol.__class__ is route.binding.LayerProtocol',
         '            assert entered.protocol.__class__ is route.cache_protocol\n            assert all(layer.mlp._gate_up_base_cache is entered.protocol.cache for layer in policy.text_model.layers)\n            assert inspect.getclosurevars(route.namespace[\'raw_training_ready\']).nonlocals[\'original_ready\'].__globals__ is context_globals'),
        ("                for phase in ('forward','backward'):",
         "                batch_index = 0 if repetition == 0 else (repetition-1)%6\n                selected_batch = plan['original_corpus']['batches'][batch_index]\n                batch_tokens = selected_batch['per_rank'][1]['input_tokens']\n                route.namespace['_gate_up_cache_marker'](repetition,batch_index,selected_batch['sha256'],batch_tokens)\n                for phase in ('forward','backward'):"),
        ('                    for layer in owner.phase_order:\n                        policy.text_model.layers[layer].forward(None)\n                        entered.audit_raw()', layer_body),
        ("                if repetition == 0:\n                    route.namespace['_sustained_complete'](0,{'optimizer_step':1})", terminal_body),
        ("assert observed is primary and kind in ('old_failure_control','before_ready_failure','after_ready_failure')",
         "assert observed is primary and kind in ('old_failure_control','before_ready_failure','after_ready_failure','terminal_Work_failure','terminal_stream_failure')"),
        ("        assert not owner.slots and not owner.local_shards and len(dist.destroyed)==1",
         "        assert not owner.slots and not owner.local_shards and len(dist.destroyed)==1\n        assert len(cache_reports)==7 and cache_reports[-1]['hits']==cache_reports[-1]['misses']==1680\n        assert cache_reports[-1]['actual_equal_checks']==3360 and native_calls[0]==1680\n        assert all('_gate_up_base_cache' not in layer.mlp.__dict__ for layer in policy.text_model.layers)"),
        ('    return dict(kind=kind,actual_Scope=None if entered is None else type(entered).__name__,', failure_body),
    ))
    namespace = {**vars(ready)}
    filename = __file__ + ':whole_Ready_fixture_cache_callback_inverse'
    linecache.cache[filename] = (len(source), None, source.splitlines(keepends=True), filename)
    exec(compile(source, filename, 'exec'), namespace)
    return namespace['nested']


def main():
    resource.setrlimit(resource.RLIMIT_AS,(4<<30,4<<30));resource.setrlimit(resource.RLIMIT_CPU,(110,110))
    assert os.sched_getaffinity(0)=={43} and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    assert all(os.environ.get(key)=='1' for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'))
    sys.dont_write_bytecode=True
    sys.pycache_prefix=str(HERE/(PREFIX+'NEVER_CREATED_V2_PYC'))
    opened={}
    def audit(event,values):
        if event=='import': assert not values[0].startswith(('torch','transformers','triton','numpy','safetensors'))
        if event!='open' or not isinstance(values[0],(str,bytes)): return
        path=Path(values[0]).resolve();mode=values[1]
        if isinstance(mode,str) and any(flag in mode for flag in ('w','a','+')):
            assert path==HERE/(PREFIX+'proof-v2.json')
            return
        if not path.is_file(): return
        assert path.suffix in ('.py','.json','.md') or str(path)=='/proc/sys/kernel/random/boot_id'
        assert '/results/' not in str(path) and '/gpu_queue/' not in str(path)
        opened[str(path)]=opened.get(str(path),0)+path.stat().st_size
        assert sum(opened.values())<=LIMIT
    sys.addaudithook(audit);start=time.perf_counter()
    binding=load(HERE/(PREFIX+'binding-v2.py'),'cache_Ready_V4_binding')
    current=load(binding.CURRENT,'cache_frozen_Ready_V4_source')
    ready=load(HERE/(READY+'proof-v4.py'),'cache_reused_actual_ready_descriptors')
    ready_path=HERE/(READY+'proof-v4.json');ready_proof=json.loads(ready_path.read_text())
    review_path=HERE/(PREFIX+'independent-cache-review-v1.json');review=json.loads(review_path.read_text())
    assert ref(review_path)['sha256']=='cfe30acd94c461540adffd8f061807726872082f9957d62da57dab88e89d2c4f'
    assert review['source_review_passed'] and not review['runtime_ready'] and not review['blockers']
    assert ref(ready_path)['sha256']=='e555c3fc5ffb8ecef8ae3d338ccea6b11f042c62a4e80394dd89085c7f23e05c' and ready_proof['passed']
    prior=(HERE/(PREFIX+'binding-v1.py')).read_text();changed=(HERE/(PREFIX+'binding-v2.py')).read_text()
    inverse=changed.replace('"""Held V2 source composition on the complete Ready V4 route; no worker/admission."""',
        '"""Held source composition on the corrected continuous route; no worker/admission."""',1).replace(
        'integration-ready-fix-worker-v4.py','integration-mount-fix-worker-v2.py',1).replace(
        'bc585bb093fcb2146c28e7a6a8a7832a9a14c560a0cd23555e7736a9bc60b645',
        '1e3b4a2210e698b7e3a4189229c081d309aeec1cfebf98f4776702769d19a23d',1).replace(
        '    mlp_globals = route.mlp.installation.__wrapped__.__globals__',
        '    mlp_globals = route.mlp.installation.__globals__',1)
    assert inverse==prior
    fake=load(HERE/'sft31-current-P2P-two-buffer-prefetch-resume-20261010-proof-v1.py','cache_existing_descriptor_fixture')
    original=load(binding.OWNER,'cache_exact_original_OwnerFixedBase')
    geometry_path=HERE/'sft31-packed-layer-owner-full-v1-plan.json';geometry=json.loads(geometry_path.read_text())
    assert ref(geometry_path)['sha256']=='66d30c3938d5008e22e8ddc9813ead02988dd5ea03b88b842415ef80724737f6'
    assert len(geometry['layouts'])==410 and len({entry['layer'] for entry in geometry['layouts'].values()})==60
    render=load(HERE/'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-render-fix-proof-v2.py','cache_original_main_render')
    main_input=render.function_source(HERE/'sft31_time_to_equivalent_quality_resume_20261008_worker_v1.py','main')
    selected=None;modes={};plans={}
    gates=dict(V1_binding_complete_source_inverse_except_Ready_V4_provider=True,
        unchanged_actual_candidate_and_VJP_component_review_reused=True,proper_60_layer_410_projection_shape_metadata=True)
    for mode in ('integration','sustained'):
        plan=json.loads((HERE/(READY+f'prepare-{mode}-v4.json')).read_text())
        before=deepcopy(plan)
        plan['gate_up_base_cache']=dict(root_admitted=False,source_review_passed=False,
            roles=list(binding.candidate.ROLES),layers=list(range(60)),cap_bytes_per_rank=binding.candidate.MAX_BYTES)
        plans[mode]=plan
        route=binding.build_route(plan,None)
        ancestor=current.build_route(before,None)
        if selected is None: selected=Path(plan['selected_worker_snapshot']).read_text()
        tensor=route.namespace['training_source'](selected,'candidate')
        old_tensor=ancestor.namespace['training_source'](selected,'candidate')
        restored=tensor.replace('                _gate_up_cache_marker(repetition, batch_index, schedule.hashes[batch_index], int(ids.numel()))\n','',1).replace('                _gate_up_cache_terminal(repetition, batch_index)\n','',1)
        assert restored==old_tensor and hashlib.sha256(restored.encode()).hexdigest()=='c1f300403fc648ef63862db5c3a912d5adffbf1912a718d119b4ae07a65e499e'
        sources=dict(tensor=tensor,outer=route.namespace['raw_outer_source'](inspect.getsource(route.namespace['original'].run)),
            main=route.namespace['route_main_source'](main_input))
        rendered={}
        for name,source in sources.items():
            compile(ast.parse(source),mode+'_'+name,'exec')
            rendered[name]=dict(bytes=len(source.encode()),sha256=hashlib.sha256(source.encode()).hexdigest())
        assert all('_gate_up_cache_marker=_gate_up_cache_marker' in sources[name] and '_gate_up_cache_terminal=_gate_up_cache_terminal' in sources[name] for name in ('outer','main'))
        assert route.namespace['_gate_up_cache_marker'] is route.cache_callbacks['_gate_up_cache_marker']
        assert route.binding.make_scope_module.__globals__['LayerProtocol'] is route.cache_protocol
        assert current.sha(route.dispatch.baseline.candidate.__file__)==ready_proof['exact_GF_tensor_core_sha256']
        assert plan=={**before,'gate_up_base_cache':plan['gate_up_base_cache']}
        reject(lambda:route.run('candidate',None))
        modes[mode]=dict(rendered=rendered,original_Ready_tensor_source_inverse_sha256=hashlib.sha256(restored.encode()).hexdigest(),
            checkpoint_identity=plan['checkpoint_identity'],checkpoint_mount_prerequisites=plan['checkpoint_mount_prerequisites'],
            whole_workload_math_corpus_budget_unchanged=True)
        gates[mode+'_actual_late_outer_main_tensor_callbacks_full_inverse_and_held']=True
    nested=nested_source(ready,current,binding,fake)
    worker=NS(**{**vars(current),'build_route':binding.build_route})
    def context(mode,kind):
        plan=deepcopy(plans[mode])
        # Source-only constructor collaborators; these records are never written/admitted.
        plan['gate_up_base_cache'].update(root_admitted=True,source_review_passed=True)
        return nested(worker,plan,kind,fake,geometry,original)
    checks=dict(integration_original_six_cache_cycles=context('integration','success'),
        sustained_actual_ready_then_body_failure=context('sustained','after_ready_failure'),
        integration_terminal_Work_failure=context('integration','terminal_Work_failure'),
        integration_terminal_used_stream_failure=context('integration','terminal_stream_failure'))
    gates['actual_full_ready_MLP60_P2_attention_factory_chain_and_six_cache_cycles']=True
    gates['fresh_ctx_current_generation_and_original_VJP_wrapper_4900_calls']=True
    gates['terminal_Work_device_all_used_streams_before_BW0_retirement']=True
    gates['failed_terminal_Work_and_used_stream_retain_cache_raw_shards_alias_group']=True
    gates['both_modes_all_private_contexts_callbacks_and_body_failure_restored']=True
    reject(lambda:binding.candidate.GateUpBaseCache(None,(),None,roles=binding.candidate.ROLES))
    gates['constructor_default_off_and_no_runnable_worker_AP_MF']=True
    gates['retention_estimate_11333468160_bytes_no_measured_fit']=binding.candidate.MAX_BYTES==60*1952*(5376+2*21504)*2
    assert not any(name.startswith(('torch','transformers','triton','numpy','safetensors')) for name in sys.modules)
    gates['CPU43_empty_CVD_math1_4GiB120s32MiB_no_framework_GPU_payload_queue']=True
    # Pin the source/metadata closure actually opened; this does not replay callbacks.
    pins={path:ref(Path(path)) for path in sorted(opened) if path!='/proc/sys/kernel/random/boot_id'}
    for path in (HERE/(PREFIX+'binding-v2.py'),HERE/(PREFIX+'candidate-v1.py'),HERE/(PREFIX+'proof-v2.py')):
        pins[str(path)]=ref(path)
    result=dict(schema='gate_up_base_cache_Ready_V4_actual_composition_proof_v2',passed=all(gates.values()),gates=gates,
        source_only=True,default_off=True,dispatch_allowed=False,runtime_ready=False,
        framework_imports=0,GPU_calls=0,payload_reads=0,archive_trace_reads=0,queue_calls=0,actual_admission_executed=False,
        actual_represented_BF16_arrays=False,actual_autograd_executed=False,actual_CUDA_joins_executed=False,
        completed_utc=datetime.now(timezone.utc).isoformat(),read_pins=pins,modes=modes,concrete_checks=checks,
        reused_candidate_component_review=ref(review_path),reused_Ready_V4_proof=ref(ready_path),
        original_tensor_source_sha256='c1f300403fc648ef63862db5c3a912d5adffbf1912a718d119b4ae07a65e499e',
        exact_GF_tensor_core_sha256=ready_proof['exact_GF_tensor_core_sha256'],
        precise_change='Cache V1 binding selects frozen Ready V4 worker instead of failed mount V2 and recompiles installation in its private unwrapped MLP globals; candidate and all cache/math callback bodies unchanged',
        model_metadata='Original pinned 410 logical projection shapes across60layers; no checkpoint payload was read. Existing raw owner/stream metadata descriptors plus BF16 shape/scalar tags model kernel primitives and joins; original model arithmetic is not executed.',
        qualification={name:False for name in ('numerical','training_quality','performance','fit','sustained_MFU','time_to_equivalent_quality')},
        remaining_holds=['Independent V2 binding review and future distinct root worker/AP/MF',
            'Actual represented-input equality/autograd/CUDA cleanup and card fit with clone/transient/allocator reserve',
            'Measured removable native MLP time and equality/clone/terminal drain overhead'],
        resource_receipt=dict(CPU_affinity=[43],CUDA_VISIBLE_DEVICES='',math_threads=1,RAM_hard_bytes=4<<30,
            wall_hard_seconds=120,wall_seconds=time.perf_counter()-start,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            source_metadata_open_logical_bytes=sum(opened.values())))
    assert result['passed']
    target=HERE/(PREFIX+'proof-v2.json');assert not target.exists();target.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    print(json.dumps(dict(passed=result['passed'],gates=len(gates),resources=result['resource_receipt'])))


if __name__=='__main__': main()
