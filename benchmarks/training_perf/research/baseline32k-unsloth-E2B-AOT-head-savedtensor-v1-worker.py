"""Default-off operation provenance screen; no model, training or speed qualification."""
import argparse
import ast
import copy
import functools
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import time
import traceback

GPU_UUID='GPU-7e8e4db9-0d09-83aa-6c18-5107564e3dc7'
OUTPUT=Path('/output/reference.json')
GENERATED=Path('/input/generated-trainer.py')
SCREEN=Path('/input/worker5.py')
MANIFEST=Path('/input/source-manifest.json')
MAX_SECONDS=180
MAX_OUTPUT=32*2**20
MAX_GRAPHS=12
MAX_NODES=600

def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

def selected_nodes(text):
    nodes=ast.parse(text).body
    options=next(x for x in nodes if isinstance(x,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='torch_compile_options' for t in x.targets))
    function=next(x for x in nodes if isinstance(x,ast.FunctionDef) and x.name=='chunked_hidden_states_selective_log_softmax')
    assert len(function.decorator_list)==1 and isinstance(function.decorator_list[0],ast.Call) and function.decorator_list[0].func.id=='_maybe_compile'
    return options,function

def install_factory_observer(module,capture):
    """Observe existing factory/compiler/partition calls and return their exact results."""
    original=module.aot_autograd
    def compiler_wrapper(compiler,stage):
        if hasattr(compiler,'compiler_fn'):
            inner=compiler.compiler_fn
            @functools.wraps(inner)
            def observed(*args,**kwargs):
                capture(stage,args[0],args[1]);return inner(*args,**kwargs)
            compiler.compiler_fn=observed
            return compiler
        @functools.wraps(compiler)
        def observed(*args,**kwargs):
            capture(stage,args[0],args[1]);return compiler(*args,**kwargs)
        return observed
    def factory(**kwargs):
        options=dict(kwargs)
        for key in ('fw_compiler','bw_compiler','inference_compiler'):
            if options.get(key) is not None:options[key]=compiler_wrapper(options[key],key)
        partition=options.get('partition_fn')
        if partition is not None:
            @functools.wraps(partition)
            def observed_partition(*args,**kw):
                capture('joint_partition_input',args[0],None)
                pair=partition(*args,**kw)
                capture('partition_forward',pair[0],None);capture('partition_backward',pair[1],None)
                return pair
            options['partition_fn']=observed_partition
        backend=original(**options)
        @functools.wraps(backend)
        def observed_backend(*args,**kw):
            capture('dynamo_input',args[0],args[1]);return backend(*args,**kw)
        return observed_backend
    module.aot_autograd=factory
    return original

def run():
    assert os.environ.get('BASELINE32K_UNSLOTH_E2B_AOT_HEAD_SAVEDTENSOR_V1_ROOT_ALLOWED')=='1'
    assert os.environ.get('NVIDIA_VISIBLE_DEVICES')==os.environ.get('CUDA_VISIBLE_DEVICES')==GPU_UUID
    expected=[int(x) for x in os.environ['BASELINE32K_EXPECTED_CPU_IDS'].split(',')]
    assert len(expected)==len(set(expected))==4 and set(expected)<=set(range(26)) and os.sched_getaffinity(0)==set(expected)
    began=time.monotonic();result=dict(schema='baseline32k_unsloth_E2B_AOT_head_savedtensor_actual_v1',closed=False,passed=False,
        stage='source_ingress',graphs=[],cases=[],MFU=None,HBM_bandwidth=None,PCIe_bandwidth=None,board_energy=None,
        performance_or_training_qualification=False,CPU_float_exception_admitted=False)
    OUTPUT.parent.mkdir(parents=True,exist_ok=True)
    def publish():
        raw=json.dumps(result,indent=2).encode();assert len(raw)<16*2**20
        assert sum(x.stat().st_size for x in OUTPUT.parent.rglob('*') if x.is_file() and not x.is_symlink())+len(raw)<MAX_OUTPUT
        tmp=OUTPUT.with_suffix('.tmp');tmp.write_bytes(raw);tmp.replace(OUTPUT)
    def timeout(*_):raise TimeoutError('Operation provenance180s bound')
    signal.signal(signal.SIGALRM,timeout);signal.alarm(MAX_SECONDS);publish()
    module=None;original_factory=None
    try:
        pins=json.loads(MANIFEST.read_text());assert pins['schema']=='baseline32k_unsloth_E2B_AOT_head_savedtensor_source_v1'
        assert digest(GENERATED)==pins['generated_sha256'] and digest(SCREEN)==pins['worker5_sha256']
        for relative,sha in pins['actual_package_source_sha256'].items():
            assert digest(Path('/env/venv/lib/python3.12/site-packages')/relative)==sha,relative
        screen=load(SCREEN,'_unchanged_screen5');result['runtime_identity']=screen.runtime_gate()
        result['source_manifest']=pins;result['stage']='framework_import';publish()
        import unsloth
        import torch
        from unsloth_zoo.temporary_patches.common import _maybe_compile,UNSLOTH_COMPILE_DISABLE,UNSLOTH_COMPILE_DISABLE_PARTIAL
        import torch._dynamo.backends.common as module
        assert not UNSLOTH_COMPILE_DISABLE and not UNSLOTH_COMPILE_DISABLE_PARTIAL
        assert torch.cuda.device_count()==1 and torch.cuda.get_device_capability(0)==(8,9)
        torch.manual_seed(3407);torch.cuda.manual_seed_all(3407)
        torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
        result['allocation']=dict(physical_GPUs=[3],visible_ordinals=[0],GPU_UUID=GPU_UUID,CPUs=expected)
        result['inputs']=dict(seed=3407,hidden_shape=[1,32,1536],head_shape=[512,1536],index_shape=[1,32],
            hidden_head_dtype='BF16',incoming_gradient_dtype='FP32',frozen_head=True,chunks=4,softcap_native=30.0,temperature=1.0,
            scope='Seeded operation-contract diagnostic at reduced sequence/vocabulary size; no retained actualmodel tensor values, no32K or speed qualification.')
        def meta(value):
            if isinstance(value,torch.Tensor):
                return dict(tensor=True,shape=[str(x) for x in value.shape],dtype=str(value.dtype),device=str(value.device),requires_grad=value.requires_grad)
            if isinstance(value,torch.fx.Node):return dict(node=value.name)
            if isinstance(value,(list,tuple)):return [meta(x) for x in value]
            if isinstance(value,dict):return {str(k):meta(v) for k,v in value.items()}
            if value is None or isinstance(value,(str,int,float,bool)):return value
            return dict(type=type(value).__module__+'.'+type(value).__qualname__,symbolic=str(value) if isinstance(value,(torch.SymInt,torch.SymFloat)) else None)
        case=None
        def capture(stage,gm,inputs):
            assert len(result['graphs'])<MAX_GRAPHS
            nodes=list(gm.graph.nodes);assert len(nodes)<=MAX_NODES and len(gm.code.encode())<2**20
            result['graphs'].append(dict(case=case,stage=stage,code=gm.code,
                nodes=[dict(name=x.name,op=x.op,target=str(x.target),args=meta(x.args),kwargs=meta(x.kwargs),
                    value=meta(x.meta.get('val',x.meta.get('example_value'))),users=[y.name for y in x.users]) for x in nodes],
                compiler_inputs=meta(inputs)))
            publish()
        original_factory=install_factory_observer(module,capture)
        options,function=selected_nodes(GENERATED.read_text());scope=dict(torch=torch,os=os,_maybe_compile=_maybe_compile)
        exec(compile(ast.Module(body=[options,function],type_ignores=[]),str(GENERATED),'exec'),scope)
        compiled=scope[function.name];eager_node=copy.deepcopy(function);eager_node.decorator_list=[]
        eager_scope=dict(torch=torch,os=os);exec(compile(ast.Module(body=[eager_node],type_ignores=[]),str(GENERATED)+':undecorated_control','exec'),eager_scope)
        eager=eager_scope[function.name];result['compiler_options']=scope['torch_compile_options']
        hidden=torch.randn((1,32,1536),device='cuda',dtype=torch.bfloat16);head=torch.randn((512,1536),device='cuda',dtype=torch.bfloat16)*0.02
        index=torch.randint(0,512,(1,32),device='cuda');incoming=torch.randn((1,32),device='cuda',dtype=torch.float32)
        result['stage']='operation_cases';publish()
        for softcap in (30.0,0.0):
            for kind,function in [('eager',eager),('compiled',compiled)]:
                case=f'{kind}_softcap_{softcap}';row=dict(case=case,softcap=softcap,diagnostic_ablation=softcap==0.0,
                    saved_tensor_devices={},strict_CPU_float_guard=True,returned=False,backward_completed=False)
                result['cases'].append(row);x=hidden.detach().clone().requires_grad_(True)
                try:
                    with screen.activation_guard(torch,row):
                        output=function(x,head,index,chunks=4,logit_scale_multiply=0.0,logit_scale_divide=0.0,logit_softcapping=softcap,temperature=1.0)
                        row['returned']=True;row['finite_output']=bool(torch.isfinite(output).all())
                        output.backward(incoming)
                        row['backward_completed']=True;row['finite_input_gradient']=bool(torch.isfinite(x.grad).all())
                        row['output_shape']=list(output.shape);row['input_gradient_shape']=list(x.grad.shape)
                except Exception as exc:
                    row.update(error=type(exc).__name__+': '+str(exc),traceback=traceback.format_exc())
                torch.cuda.synchronize();publish()
        result['saved_CPU_tensor_provenance']=None
        result['decision_scope']='Graphs/metadata support causalreview only. Do not size-whitelist CPU floats or infer a normalizer source without joining FX input/output nodes. No speed or numerical/training promotion.'
        result['passed']=len(result['graphs'])>0 and all(x['backward_completed'] for x in result['cases'] if x['case'].startswith('eager'))
    except Exception as exc:result.update(error=type(exc).__name__+': '+str(exc),traceback=traceback.format_exc())
    finally:
        if module is not None and original_factory is not None:module.aot_autograd=original_factory
        signal.alarm(0);result.update(closed=True,seconds=time.monotonic()-began);publish()
    return 0 if result['passed'] else 1

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--inside',action='store_true');args=parser.parse_args()
    if not args.inside:
        print(json.dumps(dict(default_off=True,framework_GPU_Docker_calls=0,decision='Root-only180s exact operation AOT provenance screen')));return 0
    return run()

if __name__=='__main__':raise SystemExit(main())
