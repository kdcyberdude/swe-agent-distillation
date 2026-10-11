"""Bounded source/descriptor/late-constructor controls; no generated actor run."""
import ast
import builtins
from copy import deepcopy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import sys
import time
from types import FunctionType,SimpleNamespace as NS

HERE=Path(__file__).resolve().parent
PREFIX='e2b-grpo-B1-base-gemv-fusion-actor-prep-resume-20261011-'

def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module;spec.loader.exec_module(module);return module

def rejected(callback):
    try:callback()
    except ValueError:return
    raise AssertionError('Negative must reject')

class Tensor:
    def __init__(self,shape,dtype='torch.bfloat16',device=None,contiguous=True):
        self.shape=shape;self.dtype=dtype;self.device=device or NS(type='cuda',index=0);self.contiguous=contiguous
    def is_contiguous(self):return self.contiguous

def descriptor_controls(binding,cases):
    selected=0;rejected_count=0
    for case in cases:
        _,k,widths,active=case;n=sum(widths);kind='lora' if any(active) else 'base'
        prefix=('model.layers.0.self_attn.qkv_proj' if len(widths)==3 else 'model.layers.0.self_attn.q_proj') if kind=='lora' else (
            'model.layers.0.mlp.gate_up_proj' if len(widths)==2 else 'model.layers.0.mlp.down_proj')
        base_type=type('QKVParallelLinear' if kind=='lora' else ('MergedColumnParallelLinear' if len(widths)==2 else 'RowParallelLinear'),(),{})
        base=base_type();base.prefix=prefix;base.tp_size=1;base.weight=Tensor((n,k))
        base.output_sizes=widths
        base.quant_method=type('UnquantizedLinearMethod',(),{})()
        layer=base
        if kind=='lora':
            layer=type('MergedQKVParallelLinearWithLoRA' if len(widths)==3 else 'ColumnParallelLinearWithLoRA',(),{})()
            layer.base_layer=base;layer._enable_aux_cuda_stream=False;layer.lora_config=NS(fully_sharded_loras=False)
            layer.output_slices=widths;layer.lora_a_stacked=tuple(Tensor((2,1,32,k)) for _ in widths)
            layer.lora_b_stacked=tuple(Tensor((2,1,width,32)) for width in widths)
        x=Tensor((1,k));assert binding.case_for(layer,x,None,kind,cases)==case;selected+=1
        for bad,bias in ((Tensor((2,k)),None),(Tensor((1,k),dtype='torch.float32'),None),
                (Tensor((1,k),contiguous=False),None),(Tensor((1,k),device=NS(type='cuda',index=1)),None),(x,object())):
            assert binding.case_for(layer,bad,bias,kind,cases) is None;rejected_count+=1
        base.tp_size=2;assert binding.case_for(layer,x,None,kind,cases) is None;rejected_count+=1;base.tp_size=1
        base.prefix='model.layers.0.lm_head';assert binding.case_for(layer,x,None,kind,cases) is None;rejected_count+=1;base.prefix=prefix
        if kind=='lora':
            layer._enable_aux_cuda_stream=True;assert binding.case_for(layer,x,None,kind,cases) is None;rejected_count+=1;layer._enable_aux_cuda_stream=False
            layer.lora_config.fully_sharded_loras=True;assert binding.case_for(layer,x,None,kind,cases) is None;rejected_count+=1
    return selected,rejected_count

def constructor_controls(binding):
    log=[]
    class Runner:
        def __init__(self,fail=False):
            log.append('actual_original_constructor')
            if fail:raise ValueError('retained original constructor failure')
    original=Runner.__init__
    linear=NS();base=NS()
    def importer(name,globals=None,locals=None,fromlist=(),level=0):
        if name=='vllm.model_executor.layers':return NS(linear=linear)
        if name=='vllm.lora.layers':return NS(base_linear=base)
        raise AssertionError('No real framework imports')
    def install(runner_class,linear_arg,base_arg,native,**kwargs):
        assert runner_class is Runner and linear_arg is linear and base_arg is base
        assert kwargs==dict(enabled=True,capability=(12,0),capture_operands=True)
        log.append('private_install_sentinel');return {'RAM_only':True}
    scope={**vars(binding),'install':install,'__builtins__':{**vars(builtins),'__import__':importer}}
    arm=FunctionType(binding.arm_before_capture.__code__,scope,'actual_late_constructor_wrapper',binding.arm_before_capture.__defaults__)
    arm.__kwdefaults__=binding.arm_before_capture.__kwdefaults__
    def capability():log.append('post_device_capability');return (12,0)
    arm(Runner,object(),object(),enabled=True,capability_read=capability,capture_operands=True)
    assert log==[] and Runner.__init__ is not original
    obj=Runner();assert obj._e2b_expand_binding=={'RAM_only':True} and Runner.__init__ is original
    assert log==['post_device_capability','private_install_sentinel','actual_original_constructor']
    log.clear();arm(Runner,object(),object(),enabled=True,capability_read=capability,capture_operands=True)
    rejected(lambda:Runner(fail=True));assert Runner.__init__ is original
    return True

def dataflow_controls(source):
    tree=ast.parse(source);install=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='install')
    implementation=next(n for n in install.body if isinstance(n,ast.FunctionDef) and n.name=='implementation')
    calls=[(n.lineno,ast.unparse(n.func)) for n in ast.walk(implementation) if isinstance(n,ast.Call)]
    line=lambda name:next(n for n,value in calls if value==name)
    assert line('layer.punica_wrapper.add_shrink')<line('torch.cat')<line('torch.index_select')<line('fused')<line("state['ordinal'].add_")
    assert 'meta[0].to(torch.int64)' in ast.unparse(implementation)
    assert "weight[:, 0] for weight in layer.lora_b_stacked" in ast.unparse(implementation)
    assert not any(ast.unparse(n.func)=='meta[0].item' for n in ast.walk(implementation) if isinstance(n,ast.Call))
    body=ast.unparse(implementation)
    for name in ('x','output','scratch','packed','B','meta'):assert "state['"+name+"']" in body
    register=next(n for n in install.body if isinstance(n,ast.FunctionDef) and n.name=='register')
    text=ast.unparse(register);assert 'retained_bytes <= WITNESS_CAP' in text and "states[prefix] = state" in text
    loader=next(n for n in install.body if isinstance(n,ast.FunctionDef) and n.name=='load_model')
    assert 'result = original_load' in ast.unparse(loader) and ast.unparse(loader).index('original_load')<ast.unparse(loader).index('register(runner)')
    gate=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='numerical_gate');gate_text=ast.unparse(gate)
    assert "ordinal > state['baseline']" in gate_text and "if ordinal == state['baseline']:" in gate_text
    assert 'torch.backends.cuda.matmul.allow_tf32 = False' in gate_text and 'finally:' in gate_text
    assert 'torch.backends.cuda.matmul.allow_tf32 = previous' in gate_text
    assert "2 * k * e / (1 - k * e)" in gate_text and "2 * 32 * e / (1 - 32 * e)" in gate_text
    assert 'packed.split(case[2])' in gate_text and 'reshape(len(case[2]), -1, 32)' not in gate_text
    return True

def main():
    assert os.sched_getaffinity(0)=={44} and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    assert all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'))
    resource.setrlimit(resource.RLIMIT_AS,(2**30,2**30));sys.dont_write_bytecode=True
    sys.pycache_prefix='/tmp/e2b-B1-actor-source-proof-v1';start=time.monotonic();read_bytes=0
    def audit(event,args):
        nonlocal read_bytes
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
            path=Path(os.fsdecode(args[0]));mode=args[1]
            if isinstance(mode,str) and any(c in mode for c in ('w','a','x','+')):
                assert path==HERE/(PREFIX+'source-proof-v1.json'),'Only own proof output writes'
            elif isinstance(mode,str) and path.is_file():
                assert path.suffix not in ('.so','.safetensors','.bin') and not path.is_relative_to(HERE.parents[2]/'models')
                size=path.stat().st_size;assert size<=2*2**20 and read_bytes+size<=32*2**20;read_bytes+=size
    sys.addaudithook(audit)
    binding=load(HERE/(PREFIX+'binding-v1.py'),'_actual_B1_actor_binding_source_v1')
    worker=load(HERE/(PREFIX+'worker-v1.py'),'_actual_B1_actor_controller_source_v1')
    candidate=load(binding.CANDIDATE,'_actual_frozen_B1_operation_candidate_source')
    prep=json.loads((HERE/(PREFIX+'preparation-v1.json')).read_text())
    assert hashlib.sha256(binding.CANDIDATE.read_bytes()).hexdigest()==binding.CANDIDATE_SHA
    assert binding.install(None,None,None,None) is None
    assert candidate.make('original_native_sentinel')=='original_native_sentinel'
    selected,negatives=descriptor_controls(binding,candidate.CASES);constructor_controls(binding)
    dataflow_controls((HERE/(PREFIX+'binding-v1.py')).read_text())
    seams=json.loads((HERE/(PREFIX+'runtime-seams-v1.json')).read_text());runtime=(HERE/(PREFIX+'runtime-v1.py')).read_text()
    inverse=runtime
    for before,after in reversed(seams['changes']):assert inverse.count(after)==1;inverse=inverse.replace(after,before,1)
    assert hashlib.sha256(inverse.encode()).hexdigest()==seams['original_sha256']
    assert 'sys.modules[_BINDING.__name__]=_BINDING' in runtime
    assert worker._inverse==worker._original and 'if __name__' not in worker._source.replace(worker._main_guard,'',1)
    graph=worker.graph_provider();code,provenance=worker.fork_source(graph)
    packet=worker.metadata(prep['retained_original_packet']);argv=worker.actor_command(graph,packet)
    assert argv[argv.index('--worker-extension-cls')+1]==worker.EXTENSION
    assert '--enforce-eager' not in argv and '--compilation-config' in argv
    assert 'e2b_decode_graph_head' in code and 'e2b_take_distribution_witness' in code and "_check_observation" in code
    assert "'E2B_PRIVATE_EXPAND_PLAN':str(plan_path)" in code and "_entry_sha" in code
    saved=sys.argv
    try:
        for suffix in ('binding-v1.py','runtime-v1.py','worker-v1.py','prepare-v1.py'):
            path=HERE/(PREFIX+suffix);sys.argv=[str(path)]
            exec(compile(path.read_text(),str(path),'exec'),{'__name__':'__main__','__file__':str(path)})
    finally:sys.argv=saved
    assert not any(name in sys.modules for name in ('torch','triton','vllm','numpy','safetensors'))
    record=dict(schema='e2b_B1_base_epilogue_actor_source_proof_v1',passed=True,CPU=44,CUDA_VISIBLE_DEVICES='',math_threads=1,
        seconds=time.monotonic()-start,source_metadata_bytes=read_bytes,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        gates=dict(frozen_candidate_unchanged=True,all6_source_geometries_descriptor_gate=True,
            late_post_device_constructor_and_failure_restoration=True,original_load_before_model_registration=True,
            native_shrink_then_current_B_GPU_pack_then_actual_slot_then_kernel=True,
            actual_graph_operand_copy_and_ordinal_source_order=True,quiescent_FP32_conditioning_and_TF32_finally=True,
            unequal_QKV_slice_reference_preserved=True,whole_runtime_and_current_actor_inverses=True,
            actual_actor_factory_argv_and_RPC_source_path=True,coherent_private_module_registration=True,
            physical_default_off_all4_entries=True),selected_cases=selected,negative_descriptor_controls=negatives,
        source_map=prep['source_sha256'],private_actor_fork_sha256=provenance['private_fork_sha256'],
        constructor_fixture_scope='Actual late constructor wrapper with strict named import/install sentinels; no generated actor execution or actual Torch registration',
        source_dataflow_scope='AST checks of actual implementation/load/witness/reference bodies; actual compiler/graph mutation, tensor numerics and runtime geometry held',
        framework_GPU_model_header_library_archive_trace_bytes_or_calls=0,
        actual_actor_numerical=False,actor_performance_qualified=False,whole_cycle_qualified=False,quality_qualified=False,
        remaining_holds=prep['holds'])
    target=HERE/(PREFIX+'source-proof-v1.json')
    with target.open('x') as handle:handle.write(json.dumps(record,indent=2)+'\n')
    print(json.dumps(dict(passed=True,gates=len(record['gates']),negative_descriptor_controls=negatives,read_bytes=read_bytes,seconds=record['seconds'])))

if __name__=='__main__':main()
