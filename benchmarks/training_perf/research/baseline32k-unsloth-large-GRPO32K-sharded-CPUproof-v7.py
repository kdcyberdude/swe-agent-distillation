"""CPU source/scoped-hook lifecycle proof; actual composed GPU proof is a gate."""
import ast
import copy
import functools
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import ModuleType,SimpleNamespace,MethodType

H=Path(__file__).resolve().parent
B=H.parents[1]/'results/training_perf'
WORKER=H/'baseline32k-unsloth-large-GRPO32K-sharded-worker-v7.py'
OLD=H/'baseline32k-unsloth-large-GRPO32K-sharded-worker-v6.py'
PROOF=H/'baseline32k-unsloth-large-GRPO32K-sharded-CPUproof-v7.json'
PREP=H/'baseline32k-unsloth-large-GRPO32K-sharded-PREP-v7.json'

def ref(path):
    raw=path.read_bytes();return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())

def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

class Tensor:
    def __init__(self,device='cuda',count=4):
        self.device=SimpleNamespace(type=device);self.shape=(count,);self.dtype='torch.float32';self.requires_grad=True;self.layout='torch.strided';self.count=count
    def numel(self):return self.count
    def is_floating_point(self):return True
    def detach(self):return self
    def stride(self):return (1,)
    def element_size(self):return 4

def main():
    began=time.monotonic();assert os.sched_getaffinity(0)=={43} and not PROOF.exists() and not PREP.exists()
    worker=load(WORKER,'_scoped_observer7');text=WORKER.read_text();oldtext=OLD.read_text()
    addition=text[text.index('FUNCTIONAL_GUARD_AST_SHA='):text.index('HEAD_HELPER_AST_SHA=')]
    inverse=text.replace(addition,'').replace('SHARDED_V7_ROOT_ALLOWED','SHARDED_V6_ROOT_ALLOWED').replace('sharded_actual_v7','sharded_actual_v6')
    for before,after in [("            with activation_guard(torch,result):return compiled(*args,**kwargs)","            return compiled(*args,**kwargs)"),
        (';restore_guards=None',''),("        restore_guards=bind_computational_guards(scope['torch'],model,trainer,result)\n",''),
        ("        result['functional_observer_basis']=functional_observer_basis()\n",''),
        ('            train_result=trainer.train()','            with activation_guard(torch,result):train_result=trainer.train()'),
        ('        if restore_guards is not None:restore_guards()\n',''),
        ("        assert result['computational_guard_scopes']['model_forward_calls']>0\n",''),
        ("        assert all(result['functional_boundary_guard']['counts'].get(label,0)>0 for label in ('forward_inputs','forward_outputs','saved_gradient','backward_inputs','backward_outputs'))\n",'')]:
        assert inverse.count(before)==1,before;inverse=inverse.replace(before,after)
    assert inverse==oldtext
    for name in ('native_method_sources','bind_native_stops','packed_audit','install_gradient_audit'):
        current=next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name==name)
        previous=next(n for n in ast.parse(oldtext).body if isinstance(n,ast.FunctionDef) and n.name==name)
        assert ast.dump(current,include_attributes=False)==ast.dump(previous,include_attributes=False)
    assert 'FunctionType(code,original.__globals__' in text
    names=['activation_guard','functional_cuda_boundary','functional_forward_with_guard','functional_backward_with_guard'];tree=ast.parse(text)
    bundle=ast.Module(body=[next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name) for name in names],type_ignores=[])
    assert hashlib.sha256(ast.dump(bundle,include_attributes=False).encode()).hexdigest()==worker.FUNCTIONAL_GUARD_AST_SHA
    assert worker.program((H/'baseline32k-unsloth-GRPO-official-v1.py').read_bytes())==load(OLD,'_old6').program((H/'baseline32k-unsloth-GRPO-official-v1.py').read_bytes())
    depth=0
    class Hooks:
        def __init__(self,pack,unpack):self.pack=pack;self.unpack=unpack
        def __enter__(self):
            nonlocal depth;depth+=1;return self
        def __exit__(self,*args):
            nonlocal depth;depth-=1
    fake=SimpleNamespace(Tensor=Tensor,autograd=SimpleNamespace(graph=SimpleNamespace(saved_tensors_hooks=Hooks)))
    namespace=ModuleType('_scoped7_native_fixture');trainer=type('Trainer',(),{'__module__':namespace.__name__})();oldmodule=sys.modules.get(namespace.__name__);sys.modules[namespace.__name__]=namespace
    gpu=Tensor();ctx=SimpleNamespace(saved_tensors=())
    def save(*values):ctx.saved_tensors=values
    ctx.save_for_backward=save;returned=(gpu,None)
    def forward(original_ctx,*args,**kwargs):
        assert depth==0 and original_ctx is ctx;original_ctx.save_for_backward(gpu);return returned
    def backward(original_ctx,*args,**kwargs):assert depth==0 and original_ctx is ctx;return returned
    cls=type('UnslothEfficientGRPO',(),{'forward':staticmethod(forward),'backward':staticmethod(backward)})
    namespace.UnslothEfficientGRPO=cls
    def model_forward(*args,**kwargs):assert depth>0;return returned
    owner=type('Gemma4TextModel',(),{})();owner.forward=model_forward
    model=SimpleNamespace(modules=lambda:[owner],forward=lambda *args:returned)
    result={'saved_tensor_devices':{}}
    generated=B/'baseline32k-unsloth-large-GRPO32K-sharded-v7/work/unsloth_compiled_cache/UnslothGRPOTrainer.py';gtext=generated.read_text();gnode=next(n for n in ast.parse(gtext).body if isinstance(n,ast.ClassDef) and n.name=='UnslothEfficientGRPO');source=ast.get_source_segment(gtext,gnode)
    oldsource=inspect.getsource;inspect.getsource=lambda value:source if value is cls else oldsource(value)
    try:
        restore=worker.bind_computational_guards(fake,model,trainer,result)
        assert owner.forward(gpu) is returned and depth==0
        assert cls.forward(ctx,gpu,None) is returned and depth==0
        assert cls.backward(ctx,gpu,None) is returned and depth==0
        assert result['functional_boundary_guard']['counts']['saved_gradient']==1
        for function,args in [(worker.functional_cuda_boundary,(fake,Tensor('cpu'),result,'negative')),
            (worker.functional_forward_with_guard,(fake,forward,ctx,(Tensor('cpu'),),{},result))]:
            try:function(*args);raise RuntimeError('CPU functional tensor admitted')
            except AssertionError:pass
        # The original strict classifier remains unchanged in the valid model/head scope.
        try:
            with worker.activation_guard(fake,result) as hook:hook.pack(Tensor('cpu'))
            raise RuntimeError('CPU saved float admitted')
        except AssertionError:pass
        assert depth==0
        # Exact Accelerate extraction does not recurse into the guarded text module.
        other=B/'unsloth103-accelerate-unwrap-source-v1/accelerate/utils/other.py';exnode=next(n for n in ast.parse(other.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='extract_model_from_parallel')
        top=SimpleNamespace(forward=lambda *args:returned)
        original_root=lambda self,*args:returned;top._original_forward=original_root;wrapped=functools.wraps(original_root)(lambda self,*args:returned);top.forward=MethodType(wrapped,top)
        emptyclass=type('Parallel',(),{})
        scope=dict(torch=SimpleNamespace(nn=SimpleNamespace(parallel=SimpleNamespace(DistributedDataParallel=emptyclass),DataParallel=emptyclass)),
            is_compiled_module=lambda value:False,has_compiled_regions=lambda value:False,is_deepspeed_available=lambda:False,is_torch_version=lambda *args:False,FSDP_PYTORCH_VERSION='2.0.0',MethodType=MethodType)
        exec(compile(ast.Module(body=[exnode],type_ignores=[]),str(other)+':actualextract','exec'),scope)
        assert scope['extract_model_from_parallel'](top,keep_fp32_wrapper=False) is top
        assert owner.forward(gpu) is returned and depth==0
        restore();assert owner.forward is model_forward and cls.forward is forward and cls.backward is backward
    finally:
        inspect.getsource=oldsource
        if oldmodule is None:sys.modules.pop(namespace.__name__,None)
        else:sys.modules[namespace.__name__]=oldmodule
    default=subprocess.run([sys.executable,'-B',str(WORKER)],capture_output=True,text=True,timeout=5);assert default.returncode==0 and json.loads(default.stdout)['frameworks_GPU_Docker_calls']==0
    functional_source=B/'unsloth103-func-savedhook-source-v1'
    vmap=(functional_source/'torch/_functorch/vmap.py').read_text();eager=(functional_source/'torch/_functorch/eager_transforms.py').read_text()
    assert '@doesnt_support_saved_tensors_hooks\ndef grad_and_value_impl' in eager and 'with torch.autograd.graph.disable_saved_tensors_hooks(message)' in vmap
    proof=dict(passed=True,worker=ref(WORKER),protected_worker6=ref(OLD),exact_source_inverse=True,original_program_math_objective_head_policy_unchanged=True,
        guard_AST_sha256=worker.FUNCTIONAL_GUARD_AST_SHA,original_strict_saved_classifier_unchanged=True,scoped_model_hooks_pop_before_native_forward_backward=True,
        CUDA_functional_inputs_saved_gradient_outputs_and_CPU_negative=True,original_ctx_and_return_objects_preserved=True,
        actual_Accelerate_unwrap_source_executed_inner_owner_preserved=True,terminal_method_restoration=True,known_global_savedhook_incompatibility_source_proved=True,
        actual_composed_GPU_probe_revision2_required_before_model_admission=True,compiled_opaque_internal_residency_qualified=False,
        large_native_STOP_PAD_packed410_binder_gradient_checkpoint_guards_byte_identical=True,
        framework_GPU_model_DSO_Docker_AP_Git_calls=0,seconds=time.monotonic()-began)
    PROOF.write_text(json.dumps(proof,indent=2)+'\n')
    prep=copy.deepcopy(json.loads((H/'baseline32k-unsloth-large-GRPO32K-sharded-PREP-v6.json').read_text()));prep.update(schema='baseline32k_unsloth_large_GRPO32K_sharded_PREP_v7',worker=ref(WORKER),CPU_source_proof=ref(PROOF),protected_v6=ref(OLD),
        status='SCOPED_OBSERVER_CPU_SOURCE_PROVED_ACTUAL_COMPOSED_GPU_PROBE_HELD',decision='Resolve observer incompatibility with original torch.func learner, then genuine completeGRPOupdates. Instrumentation-only; native math/rewards/head30policy unchanged.',
        source_changes='Remove unsupported wholetrainer savedhook; same strictclassifier only textmodel.forward+normalhead, pop beforefunc. CUDA metadata checks nativefunctionalinput, ctx.saved_tensors/backwardgradient/output; nativectx/math delegatedunchanged.',
        guard_coverage='Model/head savedtensors and nativefunctionalboundary gradient/output. Eagerfunctionaltemporaries/compiledopaque internal residency andphysicalwire unknown; source-config nooffload and actualparam/optimizer/KV guards remain.',
        guard_bundle_AST_sha256=worker.FUNCTIONAL_GUARD_AST_SHA,future_root_basis=dict(schema='baseline32k_unsloth_func_observer_basis_v1',guard_AST_sha256=worker.FUNCTIONAL_GUARD_AST_SHA,native_functional_class_AST_sha256=worker.FUNCTIONAL_CLASS_AST_SHA,
            native_composed_probe_revision=2,actual_native_composed_probe_passed=None,old_global_hook_negative_proved=None,CUDA_boundary_negatives_rejected=None,compiled_opaque_kernel_internal_residency_qualified=False,candidate_worker_sha256=ref(WORKER)['sha256']),
        functional_basis_required_inside_path='/input/functional-observer-basis.json',qualification='Functional pilot only; OP2overallFAIL/controloutlier retained. No numericalwholepipeline/quality/MFU/performance promotion.')
    env=prep['runtime']['environment'];env.pop('BASELINE32K_UNSLOTH_LARGE_SHARDED_V6_ROOT_ALLOWED');env['BASELINE32K_UNSLOTH_LARGE_SHARDED_V7_ROOT_ALLOWED']='1'
    for key in ['HF_HOME','TRITON_CACHE_DIR','TORCHINDUCTOR_CACHE_DIR']:env[key]=env[key].replace('large-sharded-v6-cache','large-sharded-v7-cache')
    sources=[WORKER,OLD,PROOF,Path(__file__).resolve(),generated,H/'baseline32k-unsloth-large-GRPO32K-sharded-PREP-v6.json',functional_source/'manifest.json',B/'unsloth103-accelerate-unwrap-source-v1/manifest.json',other]
    sources.extend(Path(row['path']) for row in json.loads((functional_source/'manifest.json').read_text())['files'].values())
    prep['source_sha256'].update({str(p):ref(p)['sha256'] for p in sources});prep['held_runtime_gates'].insert(0,'Actual composed native torch.func observerprobe PASS and freshroot-pinned basis before any wholemodel retry; GPUmodel guardcounts>0 andallfivefunctionalboundaryroles mandatory. Contexts/code restoration andunqualifiedopaqueinternal coverage explicit.')
    PREP.write_text(json.dumps(prep,indent=2)+'\n');print(json.dumps(dict(passed=True,worker=ref(WORKER),CPUproof=ref(PROOF),PREP=ref(PREP))))

if __name__=='__main__':main()
