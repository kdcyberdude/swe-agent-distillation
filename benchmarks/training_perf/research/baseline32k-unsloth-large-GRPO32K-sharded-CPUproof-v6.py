"""CPU-only exact source inverse and head-only compiler context/caller fixtures."""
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
from types import ModuleType,SimpleNamespace

H=Path(__file__).resolve().parent
B=H.parents[1]/'results/training_perf'
WORKER=H/'baseline32k-unsloth-large-GRPO32K-sharded-worker-v6.py'
PROOF=H/'baseline32k-unsloth-large-GRPO32K-sharded-CPUproof-v6.json'
PREP=H/'baseline32k-unsloth-large-GRPO32K-sharded-PREP-v6.json'
OLD=H/'baseline32k-unsloth-large-GRPO32K-sharded-worker-v5.py'

def ref(path):
    raw=path.read_bytes();return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())

def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

def main():
    began=time.monotonic();assert os.sched_getaffinity(0)=={43} and not PROOF.exists() and not PREP.exists()
    prior=json.loads((H/'baseline32k-unsloth-large-GRPO32K-sharded-PREP-v5.json').read_text())
    for path,sha in prior['source_sha256'].items():assert ref(Path(path))['sha256']==sha,path
    worker=load(WORKER,'_head_scoped_source');old=load(OLD,'_frozen_worker5')
    text=WORKER.read_text();before=OLD.read_text();addition=text[text.index('HEAD_HELPER_AST_SHA='):text.index('NATIVE_METHOD_SOURCE_SHA=')]
    inverse=text.replace(addition,'').replace('LARGE_SHARDED_V6_ROOT_ALLOWED','LARGE_SHARDED_V5_ROOT_ALLOWED').replace('large_GRPO32K_sharded_actual_v6','large_GRPO32K_sharded_actual_v5')
    inverse=inverse.replace(';restore_head=None','').replace("\n        result['head_operation_basis']=head_operation_basis()",'')
    inverse=inverse.replace("        restore_head=bind_head_specialization(scope['torch'],trainer,result)\n",'').replace('        if restore_head is not None:restore_head()\n','')
    assert inverse==before
    constructors=[x for x in ast.walk(ast.parse(text)) if isinstance(x,ast.Call) and isinstance(x.func,ast.Subscript) and ast.unparse(x.func)=="scope['GRPOTrainer']"]
    assert len(constructors)==1 and "os.environ.get('WORLD_SIZE','1')=='1'" in text
    assert worker.program((H/'baseline32k-unsloth-GRPO-official-v1.py').read_bytes())==old.program((H/'baseline32k-unsloth-GRPO-official-v1.py').read_bytes())
    actual_reference=B/'baseline32k-unsloth-E2B-AOT-head-savedtensor-v2/reference.json'
    actual_readout=H/'baseline32k-unsloth-E2B-AOT-head-savedtensor-v2-readout.json'
    actual_worker=H/'baseline32k-unsloth-E2B-AOT-head-savedtensor-v2-worker.py'
    mapping={'head-operation-reference.json':actual_reference,'head-operation-readout.json':actual_readout,'head-operation-worker.py':actual_worker}
    realPath=worker.Path
    class MountedPath:
        def __init__(self,value):self.value=Path(value)
        def __truediv__(self,name):return MountedPath(self.value/name)
        def read_bytes(self):return mapping[self.value.name].read_bytes()
        def read_text(self):return mapping[self.value.name].read_text()
    worker.Path=MountedPath
    try:basis=worker.head_operation_basis()
    finally:worker.Path=realPath
    assert basis['candidate_operation_predeclared_limits_passed'] and not basis['overall_operation_screen_passed']
    # Execute actual Unsloth unwrap/decorator functions with no-framework compile facades.
    routing=B/'unsloth103-compile-routing-source-v1';common_source=routing/'unsloth_zoo/temporary_patches/common.py'
    utils_source=routing/'unsloth_zoo/temporary_patches/utils.py'
    common_tree=ast.parse(common_source.read_text());utils_tree=ast.parse(utils_source.read_text())
    unwrap=next(x for x in common_tree.body if isinstance(x,ast.FunctionDef) and x.name=='unwrap_already_compiled')
    maybe=next(x for x in common_tree.body if isinstance(x,ast.FunctionDef) and x.name=='_maybe_compile')
    decorate=next(x for x in utils_tree.body if isinstance(x,ast.FunctionDef) and x.name=='torch_compile_with_fallback')
    cfg=SimpleNamespace(specialize_float=False);calls=[];raise_call=False;raise_construct=False;marker=object()
    def compile_facade(function,**kwargs):
        assert cfg.specialize_float is True;calls.append(dict(phase='construct',function=function,options=kwargs))
        if raise_construct:raise RuntimeError('fixture construct failure')
        def compiled(*args,**kw):
            assert cfg.specialize_float is True;calls.append(dict(phase='call',args=args,kwargs=kw))
            if raise_call:raise RuntimeError('fixture call failure')
            return marker
        return compiled
    fake_torch=SimpleNamespace(_dynamo=SimpleNamespace(config=cfg),compiler=SimpleNamespace(is_compiling=lambda:False),compile=compile_facade)
    modules={n:ModuleType(n) for n in ['unsloth_zoo.temporary_patches.common','unsloth_zoo.temporary_patches.utils','_fixture_common.utils','_fixture_GRPO']}
    common_scope=dict(__package__='_fixture_common',UNSLOTH_COMPILE_DISABLE=False,UNSLOTH_COMPILE_DISABLE_PARTIAL=False)
    exec(compile(ast.Module(body=[unwrap,maybe],type_ignores=[]),str(common_source)+':actualunwrap_maybe','exec'),common_scope)
    utils_scope=dict(torch=fake_torch,unwrap_already_compiled=common_scope['unwrap_already_compiled'],
        _fall_back_to_eager_on_recompile_limit=lambda compiled,*args:compiled,_eager_during_decode=lambda raw,compiled:compiled)
    exec(compile(ast.Module(body=[decorate],type_ignores=[]),str(utils_source)+':actualdecorator','exec'),utils_scope)
    modules['unsloth_zoo.temporary_patches.common']._maybe_compile=common_scope['_maybe_compile']
    modules['unsloth_zoo.temporary_patches.utils'].unwrap_already_compiled=common_scope['unwrap_already_compiled']
    modules['_fixture_common.utils'].torch_compile_with_fallback=utils_scope['torch_compile_with_fallback']
    generated=B/'baseline32k-unsloth-large-GRPO32K-sharded-v7/work/unsloth_compiled_cache/UnslothGRPOTrainer.py';gtext=generated.read_text();gtree=ast.parse(gtext)
    helper=next(x for x in gtree.body if isinstance(x,ast.FunctionDef) and x.name=='chunked_hidden_states_selective_log_softmax')
    helper_source='\n'.join(gtext.splitlines()[helper.decorator_list[0].lineno-1:helper.end_lineno])
    namespace=vars(modules['_fixture_GRPO']);namespace['torch_compile_options']=json.loads(actual_reference.read_text())['compiler_options']
    def bare(*args,**kwargs):raise RuntimeError('Synthetic numerical body must not run')
    def original(*args,**kwargs):return bare(*args,**kwargs)
    original.__wrapped__=bare;original.get_compiler_config=lambda:None;namespace[helper.name]=original
    trainer=type('Trainer',(),{'__module__':'_fixture_GRPO'})();oldmodules={n:sys.modules.get(n) for n in modules};sys.modules.update(modules)
    actual_getsource=inspect.getsource;inspect.getsource=lambda function:helper_source if function is bare else actual_getsource(function)
    result={}
    try:
        restore=worker.bind_head_specialization(fake_torch,trainer,result)
        assert cfg.specialize_float is False and result['head_only_float_specialization']['compilation_wrapper_constructed_under_specialize_true']
        assert calls[0]['function'] is bare and calls[0]['options']==dict(dynamic=True,fullgraph=True,options=namespace['torch_compile_options'])
        # Actual retained normal caller source resolves the replaced module helper.
        caller=next(x for x in ast.walk(gtree) if isinstance(x,ast.FunctionDef) and x.name=='efficient_log_softmax')
        exec(compile(ast.Module(body=[caller],type_ignores=[]),str(generated)+':actualnormalcaller','exec'),namespace)
        inputs=SimpleNamespace(shape=(1,535));returned=namespace['efficient_log_softmax'](marker,marker,inputs,batch_size=1,logit_softcapping=30.0)
        assert returned is marker and cfg.specialize_float is False and result['head_only_float_specialization']['calls']==1
        assert calls[-1]['args'][6]==30.0
        raise_call=True
        try:namespace['efficient_log_softmax'](marker,marker,inputs,batch_size=1,logit_softcapping=30.0);raise AssertionError('No call failure')
        except RuntimeError as exc:assert str(exc)=='fixture call failure'
        assert cfg.specialize_float is False and result['head_only_float_specialization']['configuration_restored']
        raise_call=False;restore();assert namespace[helper.name] is original
        raise_construct=True
        try:worker.bind_head_specialization(fake_torch,trainer,{});raise AssertionError('No construct failure')
        except RuntimeError as exc:assert str(exc)=='fixture construct failure'
        assert cfg.specialize_float is False and namespace[helper.name] is original
        raise_construct=False;cfg.specialize_float=True
        try:worker.bind_head_specialization(fake_torch,trainer,{});raise RuntimeError('Broader config change admitted')
        except AssertionError:pass
        cfg.specialize_float=False
        inspect.getsource=lambda function:helper_source.replace('chunks: int = 4','chunks: int = 5')
        try:worker.bind_head_specialization(fake_torch,trainer,{});raise RuntimeError('Wrong helper admitted')
        except AssertionError:pass
        assert namespace[helper.name] is original
    finally:
        inspect.getsource=actual_getsource
        for name,value in oldmodules.items():
            if value is None:sys.modules.pop(name,None)
            else:sys.modules[name]=value
    default=subprocess.run([sys.executable,'-B',str(WORKER)],capture_output=True,text=True,timeout=5)
    assert default.returncode==0 and json.loads(default.stdout)['frameworks_GPU_Docker_calls']==0
    small=load(H/'baseline32k-unsloth-E2B-GRPO32K-sharded-worker-v6.py','_accepted_small6_source')
    for name in ('head_operation_basis','bind_head_specialization'):
        a=next(x for x in ast.parse(WORKER.read_text()).body if isinstance(x,ast.FunctionDef) and x.name==name)
        b=next(x for x in ast.parse((H/'baseline32k-unsloth-E2B-GRPO32K-sharded-worker-v6.py').read_text()).body if isinstance(x,ast.FunctionDef) and x.name==name)
        assert ast.dump(a,include_attributes=False)==ast.dump(b,include_attributes=False)
    for name in ('native_method_sources','bind_native_stops','packed_audit','activation_guard','install_gradient_audit'):
        a=next(x for x in ast.parse(WORKER.read_text()).body if isinstance(x,ast.FunctionDef) and x.name==name)
        b=next(x for x in ast.parse(OLD.read_text()).body if isinstance(x,ast.FunctionDef) and x.name==name)
        assert ast.dump(a,include_attributes=False)==ast.dump(b,include_attributes=False)
    assert 'FunctionType(code,original.__globals__' in WORKER.read_text()
    assert json.loads((H/'baseline32k-unsloth-large-GRPO32K-sharded-CPUproof-v5.json').read_text())['passed'] is True
    proof=dict(passed=True,worker=ref(WORKER),protected_worker5=ref(OLD),exact_whole_source_inverse=True,
        original_program_math_rewards_sampling_schedule_checkpoint_observers_CPUguard_byte_identical=True,
        head_helper_AST_sha256=worker.HEAD_HELPER_AST_SHA,actual_Unsloth_unwrap_maybe_compile_decorator_CPUfacade=True,
        actual_retained_normal_caller_source_executed=True,exact_construct_and_call_float_context=True,
        configuration_restored_after_success_call_failure_and_construct_failure=True,original_module_helper_restored=True,
        wrong_helper_AST_and_prior_global_specialization_rejected=True,one_trainer_constructor_WORLD_SIZE1_isolated_consumer=True,OP2_basis=basis,accepted_small6_head_functions_AST_identical=True,large_native_STOPS_PAD_fullmodule_binder_packed_gradient_guards_AST_unchanged=True,large_binder_original_method_globals_preserved=True,
        preparation_fixture_failures=['MountedPath initially missed read_text; fixture corrected beforeGPU/AP','Normal retained caller forwardssoftcap positionally; CPUassert corrected toactualargs[6], no worker/mathchange'],
        strict_activation_guard_reused_unchanged=True,pilot_only_not_pipeline_numeric_quality_or_best=True,
        actual_GPU_compiler_learner_32K_fit_outcomes_held=True,framework_GPU_tensor_model_DSO_Docker_AP_Git_calls=0,seconds=time.monotonic()-began)
    PROOF.write_text(json.dumps(proof,indent=2)+'\n')
    prep=copy.deepcopy(prior);prep.update(schema='baseline32k_unsloth_large_GRPO32K_sharded_PREP_v6',worker=ref(WORKER),CPU_source_proof=ref(PROOF),
        protected_v5=ref(OLD),status='HEAD_ONLY_FLOAT_SPECIALIZATION_FUNCTIONAL_COMPATIBILITY_PILOT_PREPARED',
        source_changes='Exact whole inverse to5 except rootflag/schema, operationbasis, headhelper-only construct/call specialization andrestoration. Original selected program,math,30softcap,rewards,r32/G2/100sched/stop2,32Kcap,CPUactivationguard unchanged.',
        decision='Verify fullGRPO functionalcompatibility andfirstgenuinepositiveLR learnerupdate after removing provenconfiguration-scalar tensorification ONLYinheadhelper. No optimizationbest promotion.',
        candidate_operation_basis=basis,qualification='OP2candidate predeclared numericalPASS is boundedpilotbasis; overallOP2FAIL/eagercontroloutlier retained. Wholepipeline numerical/trainingquality/performance/MFU unqualified.',
        compile_scope='Only one helper global in isolatedsingle-trainer consumer generatedmodule, restoredterminal; exact unchanged helperdecoratorconstruction/calls. OriginalconfigFalse restoredafter each; no sharedinstalledfile or attention/model specialization; not instance-private cloning.')
    env=prep['runtime']['environment'];env.pop('BASELINE32K_UNSLOTH_LARGE_SHARDED_V5_ROOT_ALLOWED');env['BASELINE32K_UNSLOTH_LARGE_SHARDED_V6_ROOT_ALLOWED']='1'
    for key in ['HF_HOME','TRITON_CACHE_DIR','TORCHINDUCTOR_CACHE_DIR']:env[key]=env[key].replace('large-sharded-v5-cache','large-sharded-v6-cache')
    prep['runtime']['read_only_inputs'].extend(dict(host_path=str(path),inside_path='/input/'+name) for name,path in mapping.items())
    sources=[WORKER,PROOF,Path(__file__).resolve(),OLD,H/'baseline32k-unsloth-large-GRPO32K-sharded-PREP-v5.json',actual_reference,actual_readout,actual_worker,generated,
        H/'baseline32k-unsloth-E2B-AOT-head-savedtensor-v2-CPUproof.json',H/'baseline32k-unsloth-E2B-AOT-head-savedtensor-v2-PREP.json',common_source,utils_source,
        H/'baseline32k-unsloth-E2B-GRPO32K-sharded-worker-v6.py',H/'baseline32k-unsloth-E2B-GRPO32K-sharded-CPUproof-v6.json',H/'baseline32k-unsloth-large-GRPO32K-sharded-CPUproof-v5.json',B/'baseline32k-unsloth-large-GRPO32K-sharded-v7/reference.json']
    prep['source_sha256'].update({str(p):ref(p)['sha256'] for p in sources});prep['held_runtime_gates'].insert(0,'Fresh rootAP/NVMe largeparent+independent source review; physical0,1,5 and3SM120 exactGPU map, inside retainedlarge7helperAST/OP2basis/nativeSTOPPAD binding andhead-onlycontext. Atleast1genuineupdate; pipeline numerical/controloutlier/quality remainheld.')
    prep.update(proposed_durable_storage='Root-owned new NVMeoutput mount; /output/work andinsidefile contract unchanged.',head_operation_input_mounts=[dict(host_path=str(path),inside_path='/input/'+name) for name,path in mapping.items()])
    prep['preparation']=dict(CPU=43,max_RAM_GiB=2,framework_GPU_model_tensor_DSO_Docker_AP_Git_calls=0)
    prep['known_failure']=dict(reference=ref(B/'baseline32k-unsloth-large-GRPO32K-sharded-v7/reference.json'),first_rejected_saved_tensor='CPU FP32 scalar4B via normal compiledhead softcap30configuration path; nativeSTOPPAD load succeeded, no learnerupdate.')
    prep['compiler_context_contract']='Isolatedsingle-trainer modulehelper ONLY, True duringconstruction/call andFalse restoredfinally; noattention/modelcompiler contextchanges. NativeSTOPS/PAD/fullmodulebinder preserved.'
    PREP.write_text(json.dumps(prep,indent=2)+'\n');print(json.dumps(dict(passed=True,worker=ref(WORKER),CPUproof=ref(PROOF),PREP=ref(PREP))))

if __name__=='__main__':main()
