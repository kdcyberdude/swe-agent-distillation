"""Actual-source CPU routing fixtures; no framework/tensor/GPU qualification."""
import ast
import collections
import contextlib
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import ModuleType,SimpleNamespace

H=Path(__file__).resolve().parent
B=H.parents[1]/'results/training_perf'
PREFIX='baseline32k-unsloth-E2B-AOT-head-savedtensor-v1'
WORKER=H/(PREFIX+'-worker.py')
PROOF=H/(PREFIX+'-CPUproof.json')
PREP=H/(PREFIX+'-PREP.json')
MANIFEST=H/(PREFIX+'-source-manifest.json')
GENERATED=B/'baseline32k-unsloth-E2B-GRPO32K-sharded-v5/work/unsloth_compiled_cache/UnslothGRPOTrainer.py'
ROUTING=B/'unsloth103-compile-routing-source-v1'
AOT=B/'unsloth103-Torch-AOT-source-v1'

def ref(path):
    raw=path.read_bytes();return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())

def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

def main():
    began=time.monotonic();assert os.sched_getaffinity(0)=={44} and not PROOF.exists() and not PREP.exists() and not MANIFEST.exists()
    assert not any(x=='torch' or x.startswith('torch.') for x in sys.modules)
    worker=load(WORKER,'_operation_source_only');nodes=worker.selected_nodes(GENERATED.read_text());function=nodes[1]
    source=ast.get_source_segment(GENERATED.read_text(),function);assert source and 'device = "cpu"' not in source
    assert 'logit_softcapping * torch.tanh(chunk_logits / logit_softcapping)' in source
    assert function.decorator_list[0].func.id=='_maybe_compile'
    # Execute the actual factory/class source with no-framework compiler facades.
    common=ROUTING/'torch/_dynamo/backends/common.py';tree=ast.parse(common.read_text())
    selected=[x for x in tree.body if isinstance(x,(ast.ClassDef,ast.FunctionDef)) and x.name in ('AotAutograd','aot_autograd')]
    calls=[];markers={key:object() for key in ['fw','bw','inference']}
    class Serializable:
        def __init__(self,fn):self.compiler_fn=fn
        def __call__(self,*args,**kwargs):return self.compiler_fn(*args,**kwargs)
    def compiler(key):
        def apply(gm,inputs):calls.append((key,gm,inputs));return markers[key]
        return Serializable(apply)
    gm=SimpleNamespace(name='samegraph');inputs=[object()];fw,bw,inference=compiler('fw'),compiler('bw'),compiler('inference')
    pair=(SimpleNamespace(name='forward'),SimpleNamespace(name='backward'))
    def partition(graph,*args,**kwargs):calls.append(('partition',graph,args,kwargs));return pair
    def simplified(graph,examples,**kwargs):
        assert graph is gm and examples is inputs
        assert kwargs['partition_fn'](graph,examples,num_fwd_outputs=1) is pair
        assert kwargs['fw_compiler'](pair[0],examples) is markers['fw']
        assert kwargs['bw_compiler'](pair[1],examples) is markers['bw']
        assert kwargs['inference_compiler'](graph,examples) is markers['inference']
        return markers
    fake_modules={'functorch.compile':ModuleType('functorch.compile'),'torch._inductor.debug':ModuleType('torch._inductor.debug')}
    fake_modules['functorch.compile'].nop=object();fake_modules['torch._inductor.debug'].enable_aot_logging=contextlib.nullcontext
    scope=dict(counters=collections.defaultdict(lambda:collections.defaultdict(int)),log=SimpleNamespace(warning=lambda *a:None,debug=lambda *a:None),
        SerializableAOTDispatchCompiler=Serializable,disable=lambda x,**kw:x,aot_module_simplified=simplified,contextlib=contextlib,
        TensorifyScalarRestartAnalysis=type('Restart',(Exception,),{}),__name__='_actual_AOT_source_fixture')
    prior={name:sys.modules.get(name) for name in fake_modules};sys.modules.update(fake_modules)
    try:
        module_ast=ast.Module(body=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0)]+selected,type_ignores=[])
        exec(compile(ast.fix_missing_locations(module_ast),str(common)+':actualclassfactory','exec'),scope)
        module=SimpleNamespace(aot_autograd=scope['aot_autograd']);events=[]
        original=worker.install_factory_observer(module,lambda stage,graph,examples:events.append((stage,graph,examples)))
        backend=module.aot_autograd(fw_compiler=fw,bw_compiler=bw,inference_compiler=inference,partition_fn=partition,decompositions={})
        assert backend(gm,inputs) is markers
        assert [x[0] for x in events]==['dynamo_input','joint_partition_input','partition_forward','partition_backward','fw_compiler','bw_compiler','inference_compiler']
        assert isinstance(fw,Serializable) and isinstance(bw,Serializable) and isinstance(inference,Serializable)
        assert calls[0][0]=='partition' and calls[0][1] is gm and calls[0][3]=={'num_fwd_outputs':1}
        # Observe actual compile_fx factory call with its original arguments unchanged.
        compilefx=ROUTING/'torch/_inductor/compile_fx.py';fx_tree=ast.parse(compilefx.read_text())
        call=next(x for x in ast.walk(fx_tree) if isinstance(x,ast.Call) and isinstance(x.func,ast.Call) and isinstance(x.func.func,ast.Attribute) and isinstance(x.func.func.value,ast.Name) and x.func.func.value.id=='dynamo_common' and x.func.func.attr=='aot_autograd')
        received={}
        def factory(**kw):received.update(kw);return lambda graph,examples:(graph,examples)
        env={name:object() for name in ['fw_compiler','bw_compiler','inference_compiler','decompositions','partition_fn','compiler_config_extra','ignore_shape_env','run_pre_grad_passes','compile_region_name']}
        env.update(dynamo_common=SimpleNamespace(aot_autograd=factory),model_=gm,example_inputs_=inputs)
        actual=eval(compile(ast.Expression(call),str(compilefx)+':actualfactorycall','eval'),env)
        assert actual==(gm,inputs) and received['keep_inference_input_mutations'] is True and received['fw_compiler'] is env['fw_compiler']
    finally:
        for name,old in prior.items():
            if old is None:sys.modules.pop(name,None)
            else:sys.modules[name]=old
    # Check actual Unsloth decorator chooses its original fullgraph factory.
    zoo=ROUTING/'unsloth_zoo/temporary_patches/common.py';zoo_tree=ast.parse(zoo.read_text())
    maybe=next(x for x in zoo_tree.body if isinstance(x,ast.FunctionDef) and x.name=='_maybe_compile')
    fakeutils=ModuleType('_zoo_fixture.utils');seen=[]
    fakeutils.torch_compile_with_fallback=lambda **kw:(seen.append(kw) or (lambda fn:fn))
    prior=sys.modules.get('_zoo_fixture.utils');sys.modules['_zoo_fixture.utils']=fakeutils
    try:
        zooscope=dict(__package__='_zoo_fixture',UNSLOTH_COMPILE_DISABLE=False,UNSLOTH_COMPILE_DISABLE_PARTIAL=False)
        exec(compile(ast.Module(body=[maybe],type_ignores=[]),str(zoo)+':actual_maybe_compile','exec'),zooscope)
        marker=object();assert zooscope['_maybe_compile'](dynamic=True,fullgraph=True,options={'same':True})(marker) is marker
        assert seen==[dict(dynamic=True,fullgraph=True,options={'same':True})]
    finally:
        if prior is None:sys.modules.pop('_zoo_fixture.utils',None)
        else:sys.modules['_zoo_fixture.utils']=prior
    default=subprocess.run([sys.executable,'-B',str(WORKER)],capture_output=True,text=True,timeout=5)
    assert default.returncode==0 and json.loads(default.stdout)['framework_GPU_Docker_calls']==0
    source_map={}
    for directory in (ROUTING,AOT):
        manifest=json.loads((directory/'manifest.json').read_text())
        for row in manifest['files']:
            path=Path(row['path']);assert ref(path)['sha256']==row['sha256']
            source_map[str(path.relative_to(directory))]=row['sha256']
    source_manifest=dict(schema='baseline32k_unsloth_E2B_AOT_head_savedtensor_source_v1',generated_sha256=ref(GENERATED)['sha256'],
        worker5_sha256=ref(H/'baseline32k-unsloth-E2B-GRPO32K-sharded-worker-v5.py')['sha256'],actual_package_source_sha256=source_map)
    MANIFEST.write_text(json.dumps(source_manifest,indent=2)+'\n')
    proof=dict(passed=True,worker=ref(WORKER),exact_retained_function_decorator_globals_AST_selected=True,
        actual_AotAutograd_class_factory_executed_with_CPU_facades=True,actual_compile_fx_factory_call_executed_with_CPU_facades=True,
        unchanged_original_compilers_partition_return_objects=True,Serializable_compiler_object_type_preserved=True,
        all_compiler_partition_stage_hooks_called=True,actual_Unsloth_maybe_compile_fullgraph_route=True,
        unchanged_strict_saved_tensor_guard=ref(H/'baseline32k-unsloth-E2B-GRPO32K-sharded-worker-v5.py'),
        source_manifest=ref(MANIFEST),default_off=json.loads(default.stdout),framework_GPU_tensor_model_DSO_Docker_calls=0,
        GPU_runtime_or_numerical_training_speed_qualification=False,seconds=time.monotonic()-began)
    PROOF.write_text(json.dumps(proof,indent=2)+'\n')
    sources=[WORKER,PROOF,Path(__file__).resolve(),MANIFEST,GENERATED,H/'baseline32k-unsloth-E2B-GRPO32K-sharded-worker-v5.py',
        H/'baseline32k-unsloth-E2B-parallel-readout-v5.json',H/'baseline32k-unsloth103-runtime-gates-v1.json',ROUTING/'manifest.json',AOT/'manifest.json']
    sources.extend(Path(row['path']) for directory in (ROUTING,AOT) for row in json.loads((directory/'manifest.json').read_text())['files'])
    prep=dict(schema='baseline32k_unsloth_E2B_AOT_head_savedtensor_PREP_v1',default_off=True,dispatch_allowed=False,
        status='CPU_SOURCE_PROVED_ROOT_ADMISSION_AND_CUDA_OUTCOMES_HELD',worker=ref(WORKER),CPUproof=ref(PROOF),source_manifest=ref(MANIFEST),
        decision='Identify actual first saved CPUscalar provenance in normal compiled native head/logprob operation before any CPUfloat exception or GPU-only lowering.',
        cheaper_evidence='Closed small5 retains4B FP32 scalar/no-grad. AOT Tensor saved list differs symbolic list; exact origin unknown. Configured Inductorcache hadno.py. Operation graph capture avoids repeating model/generation.',
        source_sha256={str(p):ref(p)['sha256'] for p in sources},GPU_indices=[3],GPU_UUIDs=[worker.GPU_UUID],kind='diagnostic',
        permitted_CPU_ids=list(range(26)),CPU_threads=4,consumer_seconds=180,parent_seconds=220,queue_seconds=240,host_RAM_GiB=12,
        max_output_MiB=32,proposed_GPU_memory_MiB=2048,model_dataset_download_bytes=0,
        runtime_environment=dict(NVIDIA_VISIBLE_DEVICES=worker.GPU_UUID,CUDA_VISIBLE_DEVICES=worker.GPU_UUID,
            BASELINE32K_UNSLOTH_E2B_AOT_HEAD_SAVEDTENSOR_V1_ROOT_ALLOWED='1',BASELINE32K_EXPECTED_CPU_IDS='<ROOT_QUEUE_EXACT_4_CORES>',
            HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
            TRITON_CACHE_DIR='/env/receipts/E2B-AOT-head-v1-cache/triton',TORCHINDUCTOR_CACHE_DIR='/env/receipts/E2B-AOT-head-v1-cache/inductor',TMPDIR='/env/tmp'),
        read_only_mounts=[])
    prep['read_only_mounts']=[dict(host_path=str(p),container_path=target) for p,target in [(WORKER,'/input/reference.py'),(GENERATED,'/input/generated-trainer.py'),(H/'baseline32k-unsloth-E2B-GRPO32K-sharded-worker-v5.py','/input/worker5.py'),(H/'baseline32k-unsloth103-runtime-gates-v1.json','/input/unsloth103-runtime-gates.json'),(MANIFEST,'/input/source-manifest.json')]]
    prep.update(consumer_command=['/env/venv/bin/python','-B','/input/reference.py','--inside'],output='/output/reference.json',
        held_runtime_gates=['Fresh root owner/lease/CPU/memory/disk/keeper/source/currentboot check and root-issued authority','Actual selecteddecorator/factory/compiler graphroute emits<=12graphs/600nodes and native rejection metadata','ReducedshapeGPU SM89 forward/backward behavior and origin mapping outcome; no scalar exemption prereq or circular model gate'],
        qualification='No model/training/32K-saturation/performance result from tinyshape observer screen; no CPUfloat exception or transferredactivation admitted.',
        CPU_preparation=dict(CPU=44,max_RAM_GiB=2,framework_GPU_model_DSO_Docker_AP_Git_calls=0))
    PREP.write_text(json.dumps(prep,indent=2)+'\n');print(json.dumps(dict(passed=True,worker=ref(WORKER),CPUproof=ref(PROOF),PREP=ref(PREP),manifest=ref(MANIFEST))))

if __name__=='__main__':main()
