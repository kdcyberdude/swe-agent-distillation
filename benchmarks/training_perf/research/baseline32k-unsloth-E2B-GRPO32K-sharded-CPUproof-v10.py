"""CPU-only proof of source-unused padding metadata routing; no new arithmetic."""
import ast,builtins,contextlib,hashlib,importlib.util,inspect,json,os,subprocess,sys,tempfile,time,types
from pathlib import Path

H=Path(__file__).resolve().parent
B=H.parents[1]/'results/training_perf'
WORKER=H/'baseline32k-unsloth-E2B-GRPO32K-sharded-worker-v10.py'
OLD=H/'baseline32k-unsloth-E2B-GRPO32K-sharded-worker-v7.py'
OUT=H/'baseline32k-unsloth-E2B-GRPO32K-sharded-CPUproof-v10.json'
GENERATED=B/'unsloth103-trainer-resume-source-v1/UnslothGRPOTrainer.py'

def pin(path):
    raw=path.read_bytes();return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())

def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

def method(text,name):
    return next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name==name)

class Tensor:
    def __init__(self,device='cuda',shape=(1,),dtype='torch.float32',requires_grad=False):
        self.device=types.SimpleNamespace(type=device);self.shape=shape;self.dtype=dtype;self.requires_grad=requires_grad
    def numel(self):
        count=1
        for n in self.shape:count*=n
        return count
    def cpu(self):raise AssertionError('Payload access forbidden in CPU source proof')
    item=tolist=numpy=to=detach=cpu

def main():
    began=time.monotonic();assert os.sched_getaffinity(0)=={44} and not OUT.exists()
    worker=load(WORKER,'_unused_metadata8');new=WORKER.read_text();old=OLD.read_text()
    protected9=H/'baseline32k-unsloth-E2B-GRPO32K-sharded-worker-v9.py'
    post_train="        if restore_generation_profile is not None:restore_generation_profile()\n        result.update(actual_global_step=int(trainer.state.global_step),trainer_metrics=train_result.metrics,\n"
    old_update="        result.update(actual_global_step=int(trainer.state.global_step),trainer_metrics=train_result.metrics,\n"
    inverse9=new.replace(post_train,old_update,1).replace('1ae6ae27dce897293a9f77c9600289c5a7a31d85429a8d50f72cf6508e327b4b','68bd5bd85d38d6dfca89e04aab2bfeeff2c71575169e485d2f6dfca65b04cb71').replace('_owned_generation_profile10','_owned_generation_profile9').replace('SHARDED_V10_ROOT_ALLOWED','SHARDED_V9_ROOT_ALLOWED').replace('sharded_actual_v10','sharded_actual_v9')
    assert inverse9==protected9.read_text()
    actual_profile_text=new;new=inverse9
    protected8=H/'baseline32k-unsloth-E2B-GRPO32K-sharded-worker-v8.py'
    profile_text=new;profile_addition=new[new.index('GENERATION_PROFILE_HELPER_SHA='):new.index('FUNCTIONAL_GUARD_AST_SHA=')]
    profile_inverse=new.replace(profile_addition,'',1).replace(';restore_generation_profile=None','',1)
    profile_inverse=profile_inverse.replace("            restore_generation_profile=bind_generation_profile_from_pinned_source(scope['torch'],model,result)\n",'',1)
    profile_inverse=profile_inverse.replace('        if restore_generation_profile is not None:restore_generation_profile()\n','',1)
    profile_inverse=profile_inverse.replace('SHARDED_V9_ROOT_ALLOWED','SHARDED_V8_ROOT_ALLOWED').replace('sharded_actual_v9','sharded_actual_v8')
    assert profile_inverse==protected8.read_text();new=profile_inverse
    restore_lines=[line.strip() for line in profile_text.splitlines() if line.strip().startswith('if restore_')]
    assert restore_lines==['if restore_generation_profile is not None:restore_generation_profile()','if restore_guards is not None:restore_guards()','if restore_head is not None:restore_head()']
    assert profile_text.count("restore_generation_profile=bind_generation_profile_from_pinned_source(scope['torch'],model,result)\n            train_result=trainer.train()") == 1
    # Exact inverse: the new version changes only metadata routing/source gates and identity.
    addition=new[new.index('FUNCTIONAL_PROBE_GUARD_AST_SHA='):new.index('def functional_cuda_boundary(')]
    basis_extra=new[new.index("    assert basis['actual_probe_guard_AST_sha256']"):new.index("    assert basis['actual_native_composed_probe_passed']")]
    inverse=new.replace(addition,'',1).replace(basis_extra,'',1)
    inverse=inverse.replace('    args,kwargs=functional_loss_metadata_route(torch,args,kwargs,result)\n','',1)
    inverse=inverse.replace("    result['unused_functional_metadata_source']=functional_metadata_source_gate(namespace['grpo_compute_loss'])\n",'',1)
    inverse=inverse.replace('FUNCTIONAL_GUARD_AST_SHA='+repr(worker.FUNCTIONAL_GUARD_AST_SHA),'FUNCTIONAL_GUARD_AST_SHA='+repr(worker.FUNCTIONAL_PROBE_GUARD_AST_SHA),1)
    inverse=inverse.replace('SHARDED_V8_ROOT_ALLOWED','SHARDED_V7_ROOT_ALLOWED').replace('sharded_actual_v8','sharded_actual_v7')
    assert inverse==old
    old_proof_path=H/'baseline32k-unsloth-E2B-GRPO32K-sharded-CPUproof-v7.json'
    old_proof=json.loads(old_proof_path.read_text());assert old_proof['passed'] and old_proof['worker']['sha256']==pin(OLD)['sha256']
    for name in ('activation_guard','functional_cuda_boundary','functional_backward_with_guard'):
        assert ast.dump(method(new,name),include_attributes=False)==ast.dump(method(old,name),include_attributes=False)
    names=('activation_guard','functional_cuda_boundary','functional_forward_with_guard','functional_backward_with_guard')
    bundle=ast.Module(body=[method(new,n) for n in names],type_ignores=[])
    assert hashlib.sha256(ast.dump(bundle,include_attributes=False).encode()).hexdigest()==worker.FUNCTIONAL_GUARD_AST_SHA
    # Compile the entire actual native module without execution, then inspect its original loss function.
    text=GENERATED.read_text();assert pin(GENERATED)['sha256']=='2a8bb6002dc50d9dba4a51f0766a2d89e0856090a7bcf8468f75a325d6f96c57'
    full=compile(text,str(GENERATED),'exec',dont_inherit=True)
    loss_code=next(n for n in full.co_consts if isinstance(n,types.CodeType) and n.co_name=='grpo_compute_loss')
    loss=types.FunctionType(loss_code,dict(__builtins__=builtins.__dict__,__name__='_native_loss_source_only'))
    source_gate=worker.functional_metadata_source_gate(loss)
    assert source_gate['removed_key_unused_by_native_loss'] and len(source_gate['literal_kwargs_get_keys'])==27
    assert source_gate['all_kwargs_uses_literal_get'] and not source_gate['wholesale_kwargs_forward_or_return']
    # A wrong loss source cannot authorize the metadata route.
    with tempfile.TemporaryDirectory(prefix='unused-padding-source-proof-') as directory:
        wrong=Path(directory)/'wrong_loss.py';wrong.write_text('def grpo_compute_loss(**kwargs):\n    return kwargs\n')
        code=compile(wrong.read_text(),str(wrong),'exec',dont_inherit=True)
        bad=types.FunctionType(next(n for n in code.co_consts if isinstance(n,types.CodeType)),dict(__builtins__=builtins.__dict__))
        try:worker.functional_metadata_source_gate(bad)
        except AssertionError:pass
        else:raise AssertionError('Wrong source authorized metadata route')
    fake=types.SimpleNamespace(Tensor=Tensor)
    tensors=[Tensor('cuda',(1,535),requires_grad=True),None,Tensor('cuda',(1,535)),None,Tensor('cuda',(262144,1536),dtype='torch.bfloat16'),Tensor('cuda',(1,535),dtype='torch.int64'),Tensor('cuda',(1,535),dtype='torch.int64'),Tensor('cuda',(1,)),.001,None,1]
    CPU_metadata=Tensor('cpu',(1,1),dtype='torch.int64')
    normalizer=Tensor('cuda',(),dtype='torch.int64')
    other=Tensor('cuda',(1,))
    extra=dict(max_left_pad=CPU_metadata,num_items_in_batch=normalizer,unchanged_nested={'tensor':other},loss_type='bnpo')
    args=tuple(tensors+[extra,None]);kwargs={};result={}
    routed_args,routed_kwargs=worker.functional_loss_metadata_route(fake,args,kwargs,result)
    assert routed_args is not args and routed_kwargs is kwargs and routed_args[11] is not extra
    assert set(extra)=={'max_left_pad','num_items_in_batch','unchanged_nested','loss_type'} and extra['max_left_pad'] is CPU_metadata
    assert set(routed_args[11])==set(extra)-{'max_left_pad'}
    assert all(routed_args[i] is args[i] for i in range(13) if i!=11)
    assert all(routed_args[11][key] is value for key,value in extra.items() if key!='max_left_pad')
    entry=result['unused_functional_metadata_routes'][0]
    assert entry['keypath']=='args[11].max_left_pad' and entry['tensor_values_read'] is False and entry['tensor_metadata']['shape']==[1,1]
    assert entry['tensor_metadata']['dtype']=='torch.int64' and entry['tensor_metadata']['device']=='namespace(type=\'cpu\')'
    # Same native context and original outputs survive the actual revised forward/backward helpers.
    gradient=Tensor('cuda',(1,535));ctx=types.SimpleNamespace(saved_tensors=(gradient,));outputs=(Tensor('cuda',()),None)
    def original(actual_ctx,*values,**named):
        assert actual_ctx is ctx and named==kwargs and set(values[11])==set(extra)-{'max_left_pad'}
        assert all(values[11][key] is value for key,value in extra.items() if key!='max_left_pad')
        return outputs
    assert worker.functional_forward_with_guard(fake,original,ctx,args,kwargs,result) is outputs
    def backward(actual_ctx,*values,**named):assert actual_ctx is ctx;return gradient
    assert worker.functional_backward_with_guard(fake,backward,ctx,(gradient,),{},result) is gradient
    assert result['functional_boundary_guard']['counts']['saved_gradient']==1
    # Named extra_kwargs also preserves all unrelated keyword identities.
    named=dict(extra_kwargs=extra,unrelated=other)
    short=tuple(tensors);rargs,rkwargs=worker.functional_loss_metadata_route(fake,short,named,result)
    assert rargs is short and rkwargs is not named and named['extra_kwargs'] is extra and rkwargs['unrelated'] is other
    assert set(rkwargs['extra_kwargs'])==set(extra)-{'max_left_pad'}
    # The represented OP3 key-absent inputs take the exact original-object path.
    absent_extra={key:value for key,value in extra.items() if key!='max_left_pad'}
    absent=tuple(tensors+[absent_extra,None]);record={}
    rargs,rkwargs=worker.functional_loss_metadata_route(fake,absent,kwargs,record)
    assert rargs is absent and rkwargs is kwargs and not record
    def unchanged(actual_ctx,*values,**named):assert actual_ctx is ctx and values[11] is absent_extra;return outputs
    assert worker.functional_forward_with_guard(fake,unchanged,ctx,absent,kwargs,record) is outputs
    assert 'unused_functional_metadata_routes' not in record
    assert worker.functional_loss_metadata_route(fake,short,kwargs,{})==(short,kwargs)
    rejected=[]
    for label,bad_extra in [('used_CPUfloat',dict(absent_extra,used=Tensor('cpu'))),('CPUinteger_normalizer',dict(absent_extra,num_items_in_batch=Tensor('cpu',(),dtype='torch.int64')))]:
        values=tuple(tensors+[bad_extra,None])
        try:worker.functional_forward_with_guard(fake,unchanged,ctx,values,{}, {})
        except AssertionError:rejected.append(label)
        else:raise AssertionError(label+' admitted')
    probe_worker=H/'baseline32k-unsloth-E2B-func-residency-operation-v3-worker.py'
    probe_readout=H/'baseline32k-unsloth-E2B-func-residency-operation-v3-readout.json'
    probe=json.loads(probe_readout.read_text());assert probe['qualification']['composed_numerical'] is True and probe['actual_outcome']['candidate_count']==probe['actual_outcome']['control_count']==2
    assert not any(isinstance(n,ast.Constant) and n.value=='max_left_pad' for n in ast.walk(ast.parse(probe_worker.read_text())))
    assert probe['actual_outcome']['overall_derived_pass'] is False and probe['actual_outcome']['negative_cases_pass'] is None
    default=subprocess.run([sys.executable,'-B',str(WORKER)],capture_output=True,text=True,timeout=5)
    assert default.returncode==0 and not default.stderr and json.loads(default.stdout)['frameworks_GPU_Docker_calls']==0
    program=(H/'baseline32k-unsloth-GRPO-official-v1.py').read_bytes()
    assert worker.program(program)==load(OLD,'_old_metadata7').program(program)
    helper_path=H/'baseline32k-unsloth103-functional-to-sustained-PREP-v4.py'
    profiler_source=B/'unsloth103-profiler-source-v1/profiler.py'
    assert pin(helper_path)['sha256']==worker.GENERATION_PROFILE_HELPER_SHA=='1ae6ae27dce897293a9f77c9600289c5a7a31d85429a8d50f72cf6508e327b4b'
    assert pin(profiler_source)['sha256']=='2e7e248cba6f46787aeb693cd3fb82a1328936dc37e41be86a8e490ea1051eb9'
    profile_tree=ast.parse(profiler_source.read_text());profile_cls=next(n for n in profile_tree.body if isinstance(n,ast.ClassDef) and n.name=='profile')
    initializer=next(n for n in profile_cls.body if isinstance(n,ast.FunctionDef) and n.name=='__init__')
    APIargs={n.arg for n in initializer.args.args+initializer.args.kwonlyargs}
    assert {'activities','record_shapes','profile_memory','with_stack','with_flops'}<=APIargs
    APIbase=next(n for n in profile_tree.body if isinstance(n,ast.ClassDef) and n.name=='_KinetoProfile')
    assert {'start','stop'}<={n.name for n in profile_cls.body if isinstance(n,ast.FunctionDef)}
    assert 'export_chrome_trace' in {n.name for n in APIbase.body if isinstance(n,ast.FunctionDef)}
    helper_tree=ast.parse(helper_path.read_text());helper_node=next(n for n in helper_tree.body if isinstance(n,ast.FunctionDef) and n.name=='bind_generation_profile')
    profile_call=next(n for n in ast.walk(helper_node) if isinstance(n,ast.Call) and ast.unparse(n.func)=='torch.profiler.profile')
    flags={k.arg:ast.literal_eval(k.value) for k in profile_call.keywords if k.arg!='activities'}
    assert flags==dict(record_shapes=False,profile_memory=False,with_stack=False,with_flops=False)
    assert not any(isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr in ('item','cpu','to','clone','copy_','synchronize') for n in ast.walk(helper_node))
    assert actual_profile_text.index(post_train)<actual_profile_text.index('        model.generate=original_generate')
    actual_path=worker.Path;actual_output=worker.OUTPUT;actual_getfile=inspect.getfile
    lifecycle=[]
    try:
        for case in ('32_completed_calls','soft_stop_after_return','early_EOS','native_generation_exception','profiler_stop_exception'):
            events=[];returned=object();original_calls=[]
            class Profiler:
                def __init__(self,**options):
                    assert {k:v for k,v in options.items() if k!='activities'}==flags
                def start(self):events.append('start')
                def stop(self):
                    events.append('stop')
                    if case=='profiler_stop_exception':raise RuntimeError('fixture profiler stop failure')
                def export_chrome_trace(self,path):events.append('export');Path(path).write_text('{}')
            mocked=types.SimpleNamespace(Tensor=Tensor,is_grad_enabled=lambda:False,profiler=types.SimpleNamespace(profile=Profiler,ProfilerActivity=types.SimpleNamespace(CPU='CPU',CUDA='CUDA')))
            owner=type('Gemma4TextModel',(),{})();state={}
            def original_forward(*args,**kwargs):
                original_calls.append(1)
                if case=='soft_stop_after_return':state['generation_profile']['began']-=31
                if case=='native_generation_exception':raise RuntimeError('fixture native generation failure')
                return returned
            owner.forward=original_forward
            def original_generate(*args,**kwargs):
                for _ in range(1 if case=='early_EOS' else 40):assert owner.forward(input_ids=types.SimpleNamespace(shape=(2,1))) is returned
                return returned
            model=types.SimpleNamespace(modules=lambda:[owner],named_modules=lambda:[('text',owner)],generate=original_generate)
            inspect.getfile=lambda value: str(profiler_source) if value is Profiler else actual_getfile(value)
            worker.Path=lambda value:helper_path if str(value)=='/input/generation-profiler-helper.py' else actual_path(value)
            with tempfile.TemporaryDirectory(prefix='generation-profiler-CPU-proof-') as directory:
                worker.OUTPUT=Path(directory)/'reference.json'
                restore=worker.bind_generation_profile_from_pinned_source(mocked,model,state)
                RL_source=B/'unsloth103-RL-wrapper-source-v1/rl.py'
                assert pin(RL_source)['sha256']=='ffdc3afe332bfa3304b7bcf293ee9dd590fbba3c0fcb4d7e8be2194851869d1c'
                RL_node=next(n for n in ast.walk(ast.parse(RL_source.read_text())) if isinstance(n,ast.FunctionDef) and n.name=='unsloth_unwrap_model_for_generation')
                @contextlib.contextmanager
                def unwrap(value,*args,**kwargs):yield value
                CM_scope=dict(contextmanager=contextlib.contextmanager,unwrap_model_for_generation=unwrap,torch=mocked,FastLanguageModel=types.SimpleNamespace(for_inference=lambda model:None,for_training=lambda *args,**kwargs:None))
                exec(compile(ast.Module(body=[RL_node],type_ignores=[]),str(RL_source)+':actualclonecontext','exec'),CM_scope)
                try:
                    with CM_scope['unsloth_unwrap_model_for_generation'](model) as actual_model:
                        outer_clone=model.generate
                        value=actual_model.generate()
                        assert model.generate is outer_clone and owner.forward is original_forward
                        if case!='early_EOS':assert actual_model.generate() is returned and model.generate is outer_clone
                except RuntimeError:
                    assert case in ('native_generation_exception','profiler_stop_exception')
                else:
                    assert case in ('32_completed_calls','soft_stop_after_return','early_EOS') and value is returned
                restore();model.generate=original_generate;restore()
                assert owner.forward is original_forward and model.generate is original_generate and state['generation_profile']['restored']
                expected=32 if case=='32_completed_calls' else (1 if case in ('soft_stop_after_return','early_EOS') else (0 if case=='native_generation_exception' else 32))
                assert len(state['generation_profile']['calls'])==expected
                assert events==(['start','stop'] if case=='profiler_stop_exception' else ['start','stop','export'])
                assert state['generation_profile_binding']['aggregate_output_limit_bytes']==worker.MAX_OUTPUT==512*2**20
                lifecycle.append(dict(case=case,completed_observed_calls=expected,events=events,original_methods_restored=True,same_return_objects=True,facade_only=True))
    finally:
        worker.Path=actual_path;worker.OUTPUT=actual_output;inspect.getfile=actual_getfile
    report=dict(passed=True,worker=pin(WORKER),protected_worker8=pin(protected8),exact_worker8_inverse_except_profile_install_restore_and_identity=True,profile_helper=pin(helper_path),actual_profiler_source=pin(profiler_source),actual_profiler_API_text_checked=True,profile_lifecycle_CPU_facades=lifecycle,protected_worker9=pin(protected9),exact_worker9_inverse_except_helper4_deferredrestore_and_identity=True,actual_RL_clone_context_source=pin(RL_source),actual_RL_clone_CM_CPU_fixture_executed=True,temporary_outer_clone_never_overwritten=True,subsequent_generation_passthrough=True,posttrain_restore_before_manual_observer_detach=True,terminal_restore_after_detach_idempotent=True,profile_only_after_heldout_initial_checkpoint=True,profile_restored_before_computational_guards=True,record_shapes_memory_stack_flops_disabled=True,no_explicit_added_tensor_copy_or_fence=True,profiler_stop_may_synchronize_diagnostic_only=True,actual_profiler_GPU_runtime_held=True,protected_worker7=pin(OLD),protected_source_proof7=pin(old_proof_path),exact_worker7_inverse_except_unused_metadata_route_source_basis_and_identity=True,
        native_loss_source=pin(GENERATED),native_loss_source_gate=source_gate,native_full_module_compile_without_exec=True,wrong_loss_source_rejected=True,
        source_gate_checks_actual_installed_function_on_bind=True,new_guard_AST_sha256=worker.FUNCTIONAL_GUARD_AST_SHA,old_probe_guard_AST_sha256=worker.FUNCTIONAL_PROBE_GUARD_AST_SHA,
        source_helper_route_AST_sha256=hashlib.sha256(ast.dump(method(new,'functional_loss_metadata_route'),include_attributes=False).encode()).hexdigest(),
        caller_dict_and_all_other_tensor_object_identities_preserved=True,original_context_and_returns_preserved=True,positional_and_keyword_route_proved=True,
        metadata_name_type_shape_only_no_values_or_transfer=True,key_absent_OP3_args_and_math_unchanged=True,OP3_reused_source=pin(probe_worker),OP3_reused_readout=pin(probe_readout),
        OP3_overall_pass_claimed=False,OP3_cached_negative_unknown_retained=True,strict_boundary_and_saved_classifier_unchanged=True,used_CPU_tensor_negatives_rejected=rejected,
        original_program_rank32_G2_32Kcap_100schedule_stop2_unchanged=True,framework_GPU_Docker_AP_queue_Git_model_tensor_calls=0,
        qualification='Source and metadata-routing semantics only; reuse original OP3 numerical evidence for exactly key-absent math. Fullpipeline/32Kquality/MFU/wire residency remain unknown.',seconds=time.monotonic()-began)
    OUT.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(pin(OUT)))

if __name__=='__main__':main()
