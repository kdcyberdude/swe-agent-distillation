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
MAX_GRAPHS=24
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

# Declared before measurement: BF16 body rounding plus four chunks/reductions.
TOLERANCES=dict(forward_max_abs=0.02,forward_relative_L2=0.002,
    input_gradient_max_abs=0.001,input_gradient_relative_L2=0.03)

def error_metrics(torch,actual,reference,max_abs,relative_L2):
    assert actual.device.type==reference.device.type=='cpu' and actual.shape==reference.shape
    actual=actual.detach().to(torch.float64);reference=reference.detach().to(torch.float64)
    absolute=(actual-reference).abs();flat=absolute.reshape(-1)
    finite=bool(torch.isfinite(actual).all() and torch.isfinite(reference).all())
    rel=float(torch.linalg.vector_norm(actual-reference)/torch.linalg.vector_norm(reference).clamp_min(1e-12))
    values,indices=torch.topk(flat,min(8,flat.numel()));ranked=[]
    for value,index in zip(values.tolist(),indices.tolist()):
        remaining=index;coords=[]
        for size in reversed(actual.shape):coords.append(remaining%size);remaining//=size
        coords=list(reversed(coords));ranked.append(dict(coordinates=coords,absolute_error=value,
            significant=value>max_abs,actual=float(actual.reshape(-1)[index]),reference=float(reference.reshape(-1)[index])))
    quantiles=torch.quantile(flat,torch.tensor([0.,.5,.9,.99,1.],dtype=torch.float64)).tolist()
    return dict(finite=finite,numel=flat.numel(),max_abs=float(flat.max()),relative_L2=rel,
        absolute_error_quantiles=dict(zip(['p0','p50','p90','p99','p100'],quantiles)),ranked_outliers=ranked,
        thresholds=dict(max_abs=max_abs,relative_L2=relative_L2),passed=finite and float(flat.max())<=max_abs and rel<=relative_L2)

def run():
    assert os.environ.get('BASELINE32K_UNSLOTH_E2B_AOT_HEAD_SAVEDTENSOR_V2_ROOT_ALLOWED')=='1'
    assert os.environ.get('NVIDIA_VISIBLE_DEVICES')==os.environ.get('CUDA_VISIBLE_DEVICES')==GPU_UUID
    expected=[int(x) for x in os.environ['BASELINE32K_EXPECTED_CPU_IDS'].split(',')]
    assert len(expected)==len(set(expected))==4 and set(expected)<=set(range(26)) and os.sched_getaffinity(0)==set(expected)
    began=time.monotonic();result=dict(schema='baseline32k_unsloth_E2B_AOT_head_savedtensor_actual_v2',closed=False,passed=False,
        stage='source_ingress',graphs=[],cases=[],MFU=None,HBM_bandwidth=None,PCIe_bandwidth=None,board_energy=None,
        performance_or_training_qualification=False,CPU_float_exception_admitted=False)
    OUTPUT.parent.mkdir(parents=True,exist_ok=True)
    def publish():
        raw=json.dumps(result,indent=2).encode();assert len(raw)<16*2**20
        assert sum(x.stat().st_size for x in OUTPUT.parent.rglob('*') if x.is_file() and not x.is_symlink())+len(raw)<MAX_OUTPUT
        tmp=OUTPUT.with_suffix('.tmp');tmp.write_bytes(raw);tmp.replace(OUTPUT)
    def timeout(*_):raise TimeoutError('Operation provenance180s bound')
    signal.signal(signal.SIGALRM,timeout);signal.alarm(MAX_SECONDS);publish()
    module=None;original_factory=None;prior_specialize=None;torch=None
    try:
        pins=json.loads(MANIFEST.read_text());assert pins['schema']=='baseline32k_unsloth_E2B_AOT_head_savedtensor_source_v2'
        assert digest(GENERATED)==pins['generated_sha256'] and digest(SCREEN)==pins['worker5_sha256']
        for relative,sha in pins['actual_package_source_sha256'].items():
            assert digest(Path('/env/venv/lib/python3.12/site-packages')/relative)==sha,relative
        screen=load(SCREEN,'_unchanged_screen5');result['runtime_identity']=screen.runtime_gate()
        result['source_manifest']=pins;result['stage']='framework_import';publish()
        import unsloth
        import torch
        from unsloth_zoo.temporary_patches.common import _maybe_compile,UNSLOTH_COMPILE_DISABLE,UNSLOTH_COMPILE_DISABLE_PARTIAL
        import torch._dynamo.backends.common as module
        from unsloth_zoo.temporary_patches.utils import eager_fallback_state
        prior_specialize=torch._dynamo.config.specialize_float
        torch._dynamo.config.specialize_float=True
        result['float_specialization']=dict(original=prior_specialize,active=True,before_compile=True,scope='Process-local fixed Python float specialization; native30.0 expression and represented inputs unchanged.')
        result['declared_tolerances']=dict(TOLERANCES,justification='Conservative BF16 matmul/softcap rounding envelopes at seeded reduced shape. Forward maxabs0.02/relL2.002; gradient maxabs.001/relL2.03. Both native eager and candidate compared to same CPUFP64 reference; no training-quality claim.')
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
        result['stage']='verification_reference';publish()
        # These copies are verification fixtures only, never a training relay/offload.
        hidden_cpu=hidden.detach().cpu();head_cpu=head.detach().cpu();index_cpu=index.detach().cpu();incoming_cpu=incoming.detach().cpu()
        reference_hidden=hidden_cpu.to(torch.float64).requires_grad_(True);reference_head=head_cpu.to(torch.float64)
        assert reference_hidden.device.type==reference_head.device.type=='cpu'
        reference_logits=reference_hidden.reshape(-1,1536)@reference_head.t()
        reference_logits=30.0*torch.tanh(reference_logits/30.0)
        reference_output=(torch.gather(reference_logits,-1,index_cpu.reshape(-1,1)).squeeze(-1)-torch.logsumexp(reference_logits,-1)).reshape(1,32)
        reference_output.backward(incoming_cpu.to(torch.float64));reference_gradient=reference_hidden.grad.detach()
        result['cases'].append(dict(case='CPU_FP64_verification_reference',device='cpu',verification_only=True,training_CPU_offload=False,
            returned=True,backward_completed=True,finite_output=bool(torch.isfinite(reference_output).all()),finite_input_gradient=bool(torch.isfinite(reference_gradient).all())))
        result['verification_copies']=dict(input_fixture_D2H_bytes=sum(x.numel()*x.element_size() for x in [hidden_cpu,head_cpu,index_cpu,incoming_cpu]),
            output_gradient_D2H_bytes=0,scope='Explicit bounded represented-input/reference and result comparison only. No CPU weights/activations in learner; noGPUFP64 operations.')
        result['stage']='operation_cases';publish();previous=None
        for kind,function in [('eager_native',eager),('compiled_specialized_native',compiled),('compiled_specialized_native_repeat',compiled)]:
            case=kind;row=dict(case=case,softcap=30.0,diagnostic_ablation=False,
                saved_tensor_devices={},strict_CPU_float_guard=True,returned=False,backward_completed=False)
            result['cases'].append(row);x=hidden.detach().clone().requires_grad_(True)
            try:
                with screen.activation_guard(torch,row):
                    output=function(x,head,index,chunks=4,logit_scale_multiply=0.0,logit_scale_divide=0.0,logit_softcapping=30.0,temperature=1.0)
                    row['returned']=True;row['finite_output']=bool(torch.isfinite(output).all())
                    output.backward(incoming)
                    row['backward_completed']=True;row['finite_input_gradient']=bool(torch.isfinite(x.grad).all())
                    row['output_shape']=list(output.shape);row['input_gradient_shape']=list(x.grad.shape)
                actual_output=output.detach().cpu();actual_gradient=x.grad.detach().cpu()
                result['verification_copies']['output_gradient_D2H_bytes']+=actual_output.numel()*actual_output.element_size()+actual_gradient.numel()*actual_gradient.element_size()
                row['forward_reference_error']=error_metrics(torch,actual_output,reference_output,TOLERANCES['forward_max_abs'],TOLERANCES['forward_relative_L2'])
                row['input_gradient_reference_error']=error_metrics(torch,actual_gradient,reference_gradient,TOLERANCES['input_gradient_max_abs'],TOLERANCES['input_gradient_relative_L2'])
                row['reference_tolerances_passed']=row['forward_reference_error']['passed'] and row['input_gradient_reference_error']['passed']
                if kind.startswith('compiled'):
                    row['fallback_registry']=eager_fallback_state()
                    carrier=compiled._unsloth_compiled_func;row['fallback_state']=dict(carrier._unsloth_fallback_state)
                    assert not row['fallback_state']['eager'] and not row['fallback_state']['pending_eager'] and row['fallback_state']['compiler_off'] is False
                    assert not row['fallback_registry'].get('chunked_hidden_states_selective_log_softmax',True)
                    assert row['saved_tensor_devices'].get('cpu',0)==0 and 'rejected_saved_tensor_metadata' not in row
                    row['actual_compiled_route_without_fallback']=True
                    if previous is not None:
                        row['repeat_output_equal']=bool(torch.equal(actual_output,previous[0]));row['repeat_gradient_equal']=bool(torch.equal(actual_gradient,previous[1]))
                        assert row['repeat_output_equal'] and row['repeat_gradient_equal']
                    previous=(actual_output,actual_gradient)
            except Exception as exc:row.update(error=type(exc).__name__+': '+str(exc),traceback=traceback.format_exc())
            torch.cuda.synchronize();publish()
        compiled_graphs=[g for g in result['graphs'] if g['case']=='compiled_specialized_native']
        stages={g['stage'] for g in compiled_graphs}
        assert {'dynamo_input','partition_forward','partition_backward','fw_compiler','bw_compiler'}<=stages
        result['CPU_tensor_nodes_in_candidate_graphs']=[dict(stage=g['stage'],node=n['name'],metadata=n['value']) for g in compiled_graphs for n in g['nodes']
            if isinstance(n['value'],dict) and n['value'].get('tensor') and n['value'].get('device')=='cpu']
        assert not result['CPU_tensor_nodes_in_candidate_graphs']
        result['actual_compiled_native_graphroute_confirmed']=True
        result['decision_scope']='Operation numerical and repeatability qualification only; no GRPO quality/MFU/bandwidth/throughput result. Source/mathsoftcap unchanged; strictCPUfloatguard and realcompilation required.'
        result['passed']=all(x['backward_completed'] and x.get('finite_output') and x.get('finite_input_gradient') and not x.get('error') for x in result['cases']) and all(x['reference_tolerances_passed'] for x in result['cases'][1:])
    except Exception as exc:result.update(error=type(exc).__name__+': '+str(exc),traceback=traceback.format_exc())
    finally:
        if module is not None and original_factory is not None:module.aot_autograd=original_factory
        if torch is not None and prior_specialize is not None:torch._dynamo.config.specialize_float=prior_specialize
        signal.alarm(0);result.update(closed=True,seconds=time.monotonic()-began);publish()
    return 0 if result['passed'] else 1

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--inside',action='store_true');args=parser.parse_args()
    if not args.inside:
        print(json.dumps(dict(default_off=True,framework_GPU_Docker_calls=0,decision='Root-only180s exact operation AOT provenance screen')));return 0
    return run()

if __name__=='__main__':raise SystemExit(main())
