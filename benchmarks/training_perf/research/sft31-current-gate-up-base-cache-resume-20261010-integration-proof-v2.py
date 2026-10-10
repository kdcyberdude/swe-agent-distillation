"""Source-only original-six cache learner: actual installed grouped MLP and entry."""
import argparse
import ast
import builtins
from copy import deepcopy
from datetime import datetime,timezone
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
from types import FunctionType,SimpleNamespace as NS

HERE=Path(__file__).resolve().parent
PREFIX='sft31-current-gate-up-base-cache-resume-20261010-'
READY='sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-ready-fix-'


def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def ref(path):
    path=Path(path).resolve();data=path.read_bytes()
    return dict(path=str(path),bytes=len(data),sha256=hashlib.sha256(data).hexdigest())


def reject(callback):
    try:callback()
    except ValueError:return
    raise AssertionError('Unsafe source contract accepted')


def full_mlp_fixture(component,ready,worker,fake):
    """Keep actual context/Scope callbacks; descriptor collaborators replace GPU primitives."""
    callback=component.nested_source(ready,worker,worker._cache_binding,fake)
    source=inspect.getsource(callback)
    start=source.index('    for spec in specs.values():')
    end=source.index('    cache_reports = []',start)
    descriptor='''    class DType(str):
        def __str__(self): return 'torch.bfloat16'
    torch.bfloat16=DType('bf16')
    torch.cuda.current_device=lambda:owner.device.index
    torch.is_grad_enabled=lambda: False
    def transpose(value):
        assert len(value.shape)==2
        return fake.Vector(tuple(reversed(value.shape)),value.dtype,value.device)
    fake.Vector.t=transpose
    fake.Vector.contiguous=lambda self:self
    fake.Vector.element_size=lambda self:self.widths[self.dtype]
    fake.Vector.is_cuda=property(lambda self:self.device.type=='cuda')
    def cat(values,dim=0):
        shape=list(values[0].shape);shape[dim]=sum(value.shape[dim] for value in values)
        if isinstance(values[0],Value):return Value(tuple(shape),values[0].tag)
        return fake.Vector(tuple(shape),values[0].dtype,values[0].device)
    torch.cat=cat
    Value.element_size=lambda self:2
    Value.contiguous=lambda self:self
    Value.untyped_storage=lambda self:NS(data_ptr=lambda:self.pointer)
    Value.__mul__=lambda self,other:Value(self.shape,(self.tag,other.tag))
    def split(value,limit,dim):
        assert dim==-2
        return [Value((*value.shape[:-2],min(limit,value.shape[-2]-offset),value.shape[-1]),
            (value.tag,offset//limit)) for offset in range(0,value.shape[-2],limit)]
    Value.split=split
    def sliced(value,index):
        assert index[0] is Ellipsis and isinstance(index[1],slice)
        return Value((*value.shape[:-1],index[1].stop-index[1].start),value.tag)
    Value.__getitem__=sliced
    native_data=Path(native.__file__).read_bytes()
    assert hashlib.sha256(native_data).hexdigest()==route.grouped_cache_reuse.NATIVE_SHA
    class PinnedNativePath:
        # Same pinned source bytes for each original hash guard; no global filesystem patch.
        def read_bytes(self):return native_data
        def read_text(self):return native_data.decode()
    route.grouped_cache_reuse.Path=lambda path: PinnedNativePath() if str(path)==native.__file__ else Path(path)
    native._METRICS={key:0 for key in ('CPU_prepared_bytes','CPU_layer_evictions','GPU_layer_transitions',
        'GPU_current_layer_bytes','GPU_peak_layer_bytes','native_forward_calls','native_repack_calls')}
    native.GPU_LAYER_LIMIT_BYTES=306561024
    native.require=worker.require
    native.torch=torch
    ns={**vars(native),'torch':torch}
    nodes=[node for node in ast.parse(native_data).body if isinstance(node,ast.FunctionDef)
        and node.name in ('_current_layer','_cache_current_layer')]
    exec(compile(ast.Module(body=nodes,type_ignores=[]),native.__file__,'exec'),ns)
    native._current_layer,native._cache_current_layer=ns['_current_layer'],ns['_cache_current_layer']
    native._native_forward.__globals__.update(torch=torch,require=worker.require,
        _native_prepared=lambda *args:native._native_prepared(*args),_METRICS=native._METRICS)
    native_calls=[0]
    def native_linear(inputs,q,scales,empty,workspace,kind,**options):
        assert options['use_fp32_reduce'] is True and options['input_dtype']==torch.bfloat16
        native_calls[0]+=1
        return Value((*inputs.shape[:-1],options['output_size_per_partition']),inputs.tag)
    marlin=NS(marlin_padded_nk=lambda n,k,g:(n,k),
        marlin_permute_scales=lambda value,**kw:fake.Vector((kw['size_n'],kw['size_k']//32),torch.bfloat16,owner.device),
        should_use_atomic_add_reduce=lambda *args:False,apply_gptq_marlin_linear=native_linear,
        marlin_make_empty=lambda device:None,marlin_make_workspace_new=lambda device:None)
    ops=NS(gptq_marlin_repack=lambda value,**kw:fake.Vector((kw['size_n'],kw['size_k']//8),torch.int32,owner.device))
    for layer in range(60):
        gate,up,down=[next(s for s in specs.values() if s['layer']==layer and s['stem'].endswith('.mlp.'+role))
            for role in ('gate_proj','up_proj','down_proj')]
        for selected,interval in ((gate,(0,21504)),(up,(21504,43008))):
            selected.update(group_stems=(gate['stem'],up['stem']),group_shape=(43008,5376),output_slice=interval)
        down.update(group_stems=(down['stem'],),group_shape=down['shape'],output_slice=(0,down['shape'][0]))
        class Projection:
            def __init__(self,spec):self._actor_native_marlin_spec=spec
            def __call__(self,value):
                context=NS(needs_input_grad=(False,))
                result=private_vjp.forward(context,value,self._actor_native_marlin_spec)
                assert context.spec==self._actor_native_marlin_spec and context.spec is not self._actor_native_marlin_spec
                assert context.owner_generation==owner.generation
                return result
        mlp=policy.text_model.layers[layer].mlp
        mlp.gate_proj,mlp.up_proj,mlp.down_proj=map(Projection,(gate,up,down))
        mlp.act_fn=lambda value:value
        mlp.forward.__globals__['torch']=torch
    for spec in specs.values():
        if 'group_shape' not in spec:spec.update(group_stems=(spec['stem'],),group_shape=spec['shape'],output_slice=(0,spec['shape'][0]))
    owner.descriptors={key:tuple(sorted(spec.items())) for key,spec in specs.items()}
    def projection(layer,phase,repetition,tokens):
        value=Value((1,tokens,5376),(repetition,layer))
        result=policy.text_model.layers[layer].mlp.forward(value)
        assert result.shape==value.shape
'''
    source=source[:start]+descriptor+source[end:]
    source=worker.seams.change(source,(
        ("        if name == 'torch': imports.append(name); return torch",
         "        if name=='qat_chunked_activations_policy_v1':return NS(TOKEN_CHUNK=1024)\n        if name=='vllm':return NS(_custom_ops=ops)\n        if name=='vllm.model_executor.layers.quantization.utils':return NS(marlin_utils=marlin)\n        if name=='vllm.scalar_type':return NS(scalar_types=NS(uint4b8='descriptor-uint4'))\n        if name == 'torch': imports.append(name); return torch"),
        ("native_calls[0]==1680","native_calls[0]==2520"),
        ("native_kernel_descriptor_calls=native_calls[0],","native_kernel_descriptor_calls=native_calls[0],\n        actual_installed_full_MLP_grouped_callback=True,actual_raw_scope_stats=entered.stats,grouped_receipts=[value for path,value in receipts if 'grouped-binding' in path],")))
    ns={**vars(ready),'ast':ast}
    filename=__file__+':actual_full_MLP_context_fixture'
    linecache.cache[filename]=(len(source),None,source.splitlines(keepends=True),filename)
    exec(compile(source,filename,'exec'),ns)
    return ns['nested']


def protected(worker,plan):
    earned=worker.read(worker.pristine.AP)
    assert worker.sha(worker.pristine.AP)=='05efe89e9c9497c188a1b497dece9275968fd5700c8085b62953bab5b05c1750'
    body=ast.parse(worker._admission_source).body[0].body
    start=next(i for i,node in enumerate(body) if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='earned' for t in node.targets))
    end=next(i for i,node in enumerate(body) if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='durations' for t in node.targets))
    fragment=ast.Module(body=body[start:end],type_ignores=[])
    admitted=deepcopy(plan);admitted.update(default_off=False,dispatch_allowed=True)
    for key in ('layer_sharded_binding','inner_mlp_replay','centered_attention','fused_attention','two_buffer_prefetch','gate_up_base_cache'):
        admitted[key].update(root_admitted=True,source_review_passed=True)
    worker.validate_mount_transition(admitted,earned['checkpoint_identity'])
    def mount(candidate,identity):
        assert candidate['checkpoint_identity']==plan['checkpoint_identity'] and candidate['checkpoint_mount_prerequisites']==plan['checkpoint_mount_prerequisites']
        assert identity==earned['checkpoint_identity']
    def check(candidate):
        ns=dict(require=worker.require,plan=candidate,EARNED_FIELD_CHANGES=worker.EARNED_FIELD_CHANGES,
            pristine=NS(AP=worker.pristine.AP,admission=lambda path:deepcopy(earned)),validate_mount_transition=mount)
        exec(compile(fragment,__file__+':actual_protected_admission_AST','exec'),ns)
    check(admitted);bad=deepcopy(admitted);bad['declared_earned_field_changes']=sorted(set(worker.EARNED_FIELD_CHANGES)-worker._CACHE_NEW_FIELDS)
    reject(lambda:check(bad));negatives=1
    for key in earned:
        if key in worker.EARNED_FIELD_CHANGES or key=='root_source_admission':continue
        bad=deepcopy(admitted);bad[key]={'unsafe':key};reject(lambda:check(bad));negatives+=1
    worker.validate_cache_transition(admitted,review={'gate_up_cache_prerequisites':worker._cache_refs})
    for key,value in (('cap_bytes_per_rank',11333468161),('represented_input_equality',False),('original_native_input_VJP',False),('roles',['down_proj']),('layers',list(range(61)))):
        bad=deepcopy(admitted);bad['gate_up_base_cache'][key]=value;reject(lambda:worker.validate_cache_transition(bad));negatives+=1
    return admitted,dict(actual_pinned_protected_admission_AST=True,negative_count=negatives)


def paired_witness_guards(worker,route):
    native_path=worker.ROOT/'grpo_workstation_lab/adapters/qat_actor_native_marlin_linear_v4.py'
    group=dict(path='descriptor-checkpoint',stems=('gate','up'))
    def context(module,mutation=None,interrupted=False):
        native=NS(__file__=str(native_path),_native_forward=lambda *args:None,_native_prepared=lambda *args:None)
        cache=NS(phase='backward',blocked_on_failed_join=False,cycle=(7,'nonce'),active_chunk=(0,0,1024),
            owner=NS(generation=7,current_layer=0),hits=2,equal_checks=2)
        with module.sibling_output_reuse(native,True) as (stats,begin,end):
            begin(group,None)
            if mutation:mutation(cache,end)
            end(interrupted=interrupted,cache_pair=(cache,(7,'nonce'),(0,0,1024),0,0))
        assert stats['cached_pairs']==1 and stats['cached_equal_checks']==2 and stats['native_logical_slices_avoided']==2
        assert stats['methods_restored'] and stats['retained_cache_empty_after_close']
    context(route.grouped_cache_reuse);context(route.grouped_cache_reuse,interrupted=True)
    mutations=[lambda c,e:setattr(c,'hits',1),lambda c,e:setattr(c,'equal_checks',1),
        lambda c,e:setattr(c,'phase','forward'),lambda c,e:setattr(c,'blocked_on_failed_join',True),
        lambda c,e:setattr(c,'cycle',(8,'nonce')),lambda c,e:setattr(c,'active_chunk',(1,0,1024)),
        lambda c,e:setattr(c.owner,'generation',8),lambda c,e:setattr(c.owner,'current_layer',1),
        lambda c,e:inspect.getclosurevars(e).nonlocals['state'].__setitem__('calls',1)]
    for mutation in mutations:reject(lambda:context(route.grouped_cache_reuse,mutation))
    old=load(HERE/'sft31-current-grouped-training-binding-resume-20261009-reuse-helper-v1.py','zero_native_original_rejected_control')
    def old_control():
        native=NS(__file__=str(native_path),_native_forward=lambda *args:None,_native_prepared=lambda *args:None)
        with old.sibling_output_reuse(native,True) as (_,begin,end):begin(group,None);end()
    reject(old_control)
    return dict(actual_new_end_normal_and_interrupted_two_witness_pair=True,zero_native_original_control_rejected=True,
        negative_count=len(mutations),source_descriptor_only=True)


def controller_guards(controller,worker,plan,checks):
    stats=checks['success']['actual_raw_scope_stats']
    grouped=checks['success']['grouped_receipts'][-1]
    active=HERE/'NEVER_CREATED_CACHE_CONTROLLER_FIXTURE'
    def verify(raw,record):
        def read(path):
            assert path in {active/f'GPU-accum-update1-grouped-binding-rank{rank}.json' for rank in range(6)}
            return deepcopy(record)
        provider=NS(**{**vars(worker),'read':read})
        callback=FunctionType(controller.verify_cache.__code__,{**controller.verify_cache.__globals__,'worker':provider},'verify_cache')
        callback(active,plan,raw,6)
    raw=[dict(stats=deepcopy(stats)) for _ in range(6)]
    verify(raw,grouped)
    count=0
    for key,value in (('hits',1679),('misses',1681),('actual_equal_checks',3359),('peak_bytes',11333468161),
                      ('bytes',1),('input_bytes',1),('blocked',True),('unconsumed_retired',1),('roles',['down_proj'])):
        bad=deepcopy(raw);bad[2]['stats']['layer_protocol']['gate_up_base_cache'][key]=value
        reject(lambda:verify(bad,grouped));count+=1
    for key,value in (('cached_pairs',839),('cached_equal_checks',1679),('native_logical_slices_avoided',1679),
                      ('logical_slice_calls',1681),('full_group_GEMMs',841),('sibling_hits',839),
                      ('source_guard_failures',1),('input_guard_misses',1),('methods_restored',False),('new_VJP_arithmetic',True)):
        bad=deepcopy(grouped);bad['stats']['reuse'][key]=value
        reject(lambda:verify(raw,bad));count+=1
    return dict(actual_controller_accepts_actual_source_scope_and_grouped_receipts=True,negative_count=count,
        no_actual_runtime_or_receipt_files_read=True)


def main():
    resource.setrlimit(resource.RLIMIT_AS,(4<<30,4<<30));resource.setrlimit(resource.RLIMIT_CPU,(110,110))
    assert os.sched_getaffinity(0)=={43} and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    assert all(os.environ.get(key)=='1' for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'))
    sys.dont_write_bytecode=True
    sys.pycache_prefix=str(HERE/(PREFIX+'NEVER_CREATED_INTEGRATION_V2_PYC'))
    opened={}
    def audit(event,values):
        if event=='import':assert not values[0].startswith(('torch','transformers','triton','numpy','safetensors'))
        if event!='open' or not isinstance(values[0],(str,bytes)):return
        path=Path(values[0]).resolve();mode=values[1]
        if isinstance(mode,str) and any(flag in mode for flag in ('w','a','+')):
            assert path==HERE/(PREFIX+'integration-proof-v2.json');return
        if not path.is_file():return
        assert path.suffix in ('.py','.json','.md') or str(path)=='/proc/sys/kernel/random/boot_id'
        assert '/results/' not in str(path) and '/gpu_queue/' not in str(path)
        opened[str(path)]=opened.get(str(path),0)+path.stat().st_size
        assert sum(opened.values())<=32*1024**2
    sys.addaudithook(audit);begin=time.perf_counter()
    prepare=load(HERE/(PREFIX+'prepare-v2.py'),'actual_cache_learner_prepare');worker=prepare.worker
    controller=load(HERE/(PREFIX+'controller-v2.py'),'actual_cache_learner_controller')
    plan=prepare.build();admitted,protected_record=protected(worker,plan)
    component=load(HERE/(PREFIX+'proof-v2.py'),'frozen_component_fixture_constructor')
    ready=load(HERE/(READY+'proof-v4.py'),'frozen_actual_ready_fixture')
    fake=load(HERE/'sft31-current-P2P-two-buffer-prefetch-resume-20261010-proof-v1.py','actual_descriptor_primitives')
    geometry=worker.read(HERE/'sft31-packed-layer-owner-full-v1-plan.json')
    original=load(worker._cache_binding.OWNER,'actual_original_owner')
    nested=full_mlp_fixture(component,ready,worker,fake)
    checks={kind:nested(worker,admitted,kind,fake,geometry,original) for kind in
        ('success','terminal_Work_failure','terminal_stream_failure')}
    group=checks['success']['grouped_receipts'][-1]['stats']['reuse']
    assert group['cached_pairs']==840 and group['cached_equal_checks']==1680 and group['native_logical_slices_avoided']==1680
    assert group['logical_slice_calls']==1680 and group['full_group_GEMMs']==group['sibling_hits']==840
    assert group['methods_restored'] and group['retained_cache_empty_after_close'] and not group['new_VJP_arithmetic']
    render=load(HERE/'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-render-fix-proof-v2.py','render_original_input')
    route=worker.build_route(plan,None);ancestor=worker._ready.build_route(worker.read(HERE/(READY+'prepare-integration-v4.json')),None)
    witness_checks=paired_witness_guards(worker,route)
    controller_checks=controller_guards(controller,worker,plan,checks)
    launch_path=HERE/(PREFIX+'integration-launch-proof-v2.json');launch=worker.read(launch_path)
    assert launch['passed'] and launch['checks']['positive']['actual_selected_factory_and_normal_ready']
    assert launch['checks']['negative_missing_guard']['missing_guard_rejected']
    assert ref(HERE/(PREFIX+'worker-v2.py'))['sha256']==launch['reviewed_source_sha256'][str(HERE/(PREFIX+'worker-v2.py'))]
    selected=Path(plan['selected_worker_snapshot']).read_text()
    tensor=route.namespace['training_source'](selected,'candidate')
    restored=tensor.replace('                _gate_up_cache_marker(repetition, batch_index, schedule.hashes[batch_index], int(ids.numel()))\n','',1).replace('                _gate_up_cache_terminal(repetition, batch_index)\n','',1)
    assert restored==ancestor.namespace['training_source'](selected,'candidate')
    assert hashlib.sha256(restored.encode()).hexdigest()=='c1f300403fc648ef63862db5c3a912d5adffbf1912a718d119b4ae07a65e499e'
    sources=dict(tensor=tensor,outer=route.namespace['raw_outer_source'](inspect.getsource(route.namespace['original'].run)),
        main=route.namespace['route_main_source'](render.function_source(HERE/'sft31_time_to_equivalent_quality_resume_20261008_worker_v1.py','main')),
        controller=controller.controller_source(plan))
    rendered={}
    for name,source in sources.items():
        compile(ast.parse(source),name,'exec');rendered[name]=dict(bytes=len(source.encode()),sha256=hashlib.sha256(source.encode()).hexdigest())
    assert plan['source_check']['executed_training_source_sha256']==rendered['tensor']['sha256']
    assert worker.sha(route.dispatch.baseline.candidate.__file__)=='2812a8e5cba38798340a271f59c6a35d1850974815fb970515067ac6c1a5060c'
    gates=dict(actual_installed_full_MLP60_grouped_callbacks_original_six=True,
        two_exact_same_chunk_input_witnesses_before_native_zero_call_pair=True,
        full_original_Ready_MLP_P2_GPU_attention_runtime_ready_context_retained=True,
        terminal_Work_device_used_stream_joins_before_retirement=True,
        failed_joins_retain_input_output_raw_slots_shards_aliases_group=True,
        actual_pristine_protected_admission_AST_and_negative_missing_earned=True,
        actual_physical_main_full_new_admission_factory_ready_before_model=True,
        actual_controller_source_receipts_and19_unsafe_counts_storage_negatives=True,
        original_zero_native_control_rejected_and9_unsafe_pair_negatives=True,
        actual_outer_main_tensor_controller_parse_compile=True,
        tensor_whole_source_inverse_and_original_GF_core=True,
        original_six_count_cache_cap_and_native_VJP_source_only=True,
        CPU43_empty_CVD_math1_4GiB120s32MiB_source_only=True)
    result=dict(schema='original_six_gate_up_cache_learner_source_proof_v2',passed=all(gates.values()),gates=gates,
        source_only=True,default_off=True,dispatch_allowed=False,runtime_ready=False,framework_imports=0,GPU_calls=0,
        payload_reads=0,archive_trace_reads=0,queue_calls=0,actual_admission_executed=False,
        actual_BF16_arrays=False,actual_autograd=False,actual_CUDA_joins=False,concrete_checks=checks,
        protected_comparison=protected_record,rendered=rendered,
        paired_witness_guards=witness_checks,controller_guards=controller_checks,
        actual_physical_script_entry_proof=ref(launch_path),
        precise_change='Bind frozen cache candidate V1 and Ready component V2; only exact two current backward cache hit/equality witnesses allow grouped zero-native-call completion; original native input VJP and every unrelated protected workload field unchanged.',
        max_cache_retention_bytes_per_rank=11333468160,expected_cache_counts=worker.cache_counts(6),
        original_tensor_source_sha256=hashlib.sha256(restored.encode()).hexdigest(),
        exact_GF_tensor_core_sha256='2812a8e5cba38798340a271f59c6a35d1850974815fb970515067ac6c1a5060c',
        qualification={name:False for name in ('fit','numerical','training_quality','performance','sustained_MFU')},
        remaining_holds=['Independent learner review and root admission','Actual max-shape fit/equality/autograd and finite original-six runtime','Measured time and energy gain before any sustained promotion'],
        resource_receipt=dict(CPU_affinity=[43],CUDA_VISIBLE_DEVICES='',math_threads=1,RAM_hard_bytes=4<<30,
            wall_hard_seconds=120,wall_seconds=time.perf_counter()-begin,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            source_metadata_open_logical_bytes=sum(opened.values())),completed_utc=datetime.now(timezone.utc).isoformat(),
        reviewed_source_sha256={path:ref(path)['sha256'] for path in sorted(opened) if path!='/proc/sys/kernel/random/boot_id'})
    target=HERE/(PREFIX+'integration-proof-v2.json');assert not target.exists();worker.write(target,result)
    print(json.dumps(dict(passed=True,gates=len(gates),resource_receipt=result['resource_receipt'])))


if __name__=='__main__':main()
