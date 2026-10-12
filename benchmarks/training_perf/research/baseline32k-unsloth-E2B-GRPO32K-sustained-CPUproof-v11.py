"""CPU-only proof of source-unused padding metadata routing; no new arithmetic."""
import ast,builtins,hashlib,importlib.util,inspect,json,os,subprocess,sys,tempfile,time,types
from pathlib import Path

H=Path(__file__).resolve().parent
B=H.parents[1]/'results/training_perf'
WORKER=H/'baseline32k-unsloth-E2B-GRPO32K-sustained-worker-v11.py'
OLD=H/'baseline32k-unsloth-E2B-GRPO32K-sharded-worker-v7.py'
OUT=H/'baseline32k-unsloth-E2B-GRPO32K-sustained-CPUproof-v11.json'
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
    protected8=H/'baseline32k-unsloth-E2B-GRPO32K-sharded-worker-v8.py'
    preparation=H/'baseline32k-unsloth103-functional-to-sustained-PREP-v1.json'
    template=json.loads(preparation.read_text());expected=protected8.read_text()
    for before,after in template['minimum_worker_delta']['E2B_replacements']:
        assert expected.count(before)==1;expected=expected.replace(before,after,1)
    expected=expected.replace('SHARDED_V8_ROOT_ALLOWED','SUSTAINED_V11_ROOT_ALLOWED').replace('baseline32k_unsloth_E2B_GRPO32K_sharded_actual_v8','baseline32k_unsloth_E2B_GRPO32K_sustained_actual_v11')
    before_scope='Two actual updates under original100-step schedule/G2 on physicalGPU3,4 in concurrentdiagnostic separate32768-cap singleprocessCUDA-sharded GPU-checkpointing cohort. Actualoccupancy differs fromconfiguredcap; no600s/MFU/bandwidth/quality/convergence claim.'
    after_scope='Continuous predetermined600s afteroriginal10-step LRwarmup underunchanged100schedule/G2/r32/combined32768cap onphysicalGPU3,4; stopatnextauditedoptimizerboundary. Naturaloccupancy andallphases/waits retained. First/terminal parameterdelta audits provide lowerbound coverage; usefulMFU/physicalbandwidth/energy/quality remainunknown withoutjoinedcollectors andnumerator.'
    expected=expected.replace(before_scope,after_scope,1);assert expected==new
    sustained_text=new;new=protected8.read_text()
    assert 'bind_generation_profile' not in sustained_text and 'torch.profiler' not in sustained_text
    assert worker.MAX_SECONDS==2400 and worker.MAX_LOSS_ROWS==1600 and worker.SCREEN_STEPS==100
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
    audit_node=next(n for n in ast.walk(ast.parse(sustained_text)) if isinstance(n,ast.ClassDef) and n.name=='Audit')
    clock=[0.];published=[];control=types.SimpleNamespace(should_training_stop=False,should_save=True)
    ledger=dict(loss_inputs=[dict(coverage_known=True,finite_advantages=True,nonzero_advantages=True,active_completion_tokens=1)]*2,steps=[])
    scope=dict(TrainerCallback=object,deadline=lambda:None,SCREEN_STEPS=100,time=types.SimpleNamespace(monotonic=lambda:clock[0]),utc=lambda:'CPU-clock-'+str(clock[0]),result=ledger,
        trainable={},torch=types.SimpleNamespace(),publish=lambda:published.append(clock[0]),placement_audit=lambda *args:None)
    exec(compile(ast.Module(body=[audit_node],type_ignores=[]),'<actual sustained Audit source>','exec'),scope)
    callback=scope['Audit']();args=types.SimpleNamespace(gradient_accumulation_steps=2);state=types.SimpleNamespace(global_step=9)
    optimizer=types.SimpleNamespace(param_groups=[dict(lr=0.)])
    clock[0]=100.;callback.on_step_begin(args,state,control);assert 'sustained_window' not in ledger
    clock[0]=101.;callback.on_pre_optimizer_step(args,state,control,optimizer=optimizer);assert not callback.terminal
    ledger['steps'].append(dict(step=10));state.global_step=10;clock[0]=102.;callback.on_step_end(args,state,control)
    assert not control.should_training_stop
    clock[0]=110.;callback.on_step_begin(args,state,control);window=ledger['sustained_window']
    assert window['t0']==110. and window['end']==710. and window['start_global_step']==10 and window['continuous_seconds']==600
    optimizer.param_groups[0]['lr']=5e-6;clock[0]=709.999;callback.on_pre_optimizer_step(args,state,control,optimizer=optimizer)
    assert not callback.terminal and callback.audit
    ledger['steps'].append(dict(step=11));state.global_step=11;clock[0]=710.05;callback.on_step_end(args,state,control)
    assert not control.should_training_stop  # Clock crosses after pre-optimizer: stop at the next audited optimizer boundary.
    clock[0]=715.;callback.on_step_begin(args,state,control);assert ledger['sustained_window'] is window
    clock[0]=725.;callback.on_pre_optimizer_step(args,state,control,optimizer=optimizer);assert callback.terminal and callback.audit
    ledger['steps'].append(dict(step=12));state.global_step=12;clock[0]=730.;callback.on_step_end(args,state,control)
    assert control.should_training_stop and not control.should_save and window['end']-window['t0']==600
    # Original schedule exhaustion before a full window cannot qualify a600-second result.
    try:assert 'sustained_window' in ledger and 700.>=ledger['sustained_window']['end']
    except AssertionError:pass
    else:raise AssertionError('Incomplete600 window admitted')
    state.global_step=100
    try:callback.on_step_begin(args,state,control)
    except AssertionError:pass
    else:raise AssertionError('Original100schedule silently extended')
    report=dict(passed=True,worker=pin(WORKER),protected_functional_worker8=pin(protected8),sustained_control_template=pin(preparation),exact_worker8_control_delta_from_PREP1=True,profile_disabled=True,original100schedule_and10LRwarmup_unchanged=True,fixed600_after_first_step_boundary_global10=True,window_never_reset_or_best_selected=True,terminal_parameter_audit_and_stop_boundary_CPU_proved=True,post_preoptimizer_clock_crossing_overshoot_retained=True,original100_exhaustion_before600_unqualified=True,actual_native_Audit_source_CPU_fixture_only=True,counters_energy_useful_FLOP_numerator_and_current_keeper_authority_qualified=False,protected_worker7=pin(OLD),protected_source_proof7=pin(old_proof_path),exact_worker7_inverse_except_unused_metadata_route_source_basis_and_identity=True,
        native_loss_source=pin(GENERATED),native_loss_source_gate=source_gate,native_full_module_compile_without_exec=True,wrong_loss_source_rejected=True,
        source_gate_checks_actual_installed_function_on_bind=True,new_guard_AST_sha256=worker.FUNCTIONAL_GUARD_AST_SHA,old_probe_guard_AST_sha256=worker.FUNCTIONAL_PROBE_GUARD_AST_SHA,
        source_helper_route_AST_sha256=hashlib.sha256(ast.dump(method(new,'functional_loss_metadata_route'),include_attributes=False).encode()).hexdigest(),
        caller_dict_and_all_other_tensor_object_identities_preserved=True,original_context_and_returns_preserved=True,positional_and_keyword_route_proved=True,
        metadata_name_type_shape_only_no_values_or_transfer=True,key_absent_OP3_args_and_math_unchanged=True,OP3_reused_source=pin(probe_worker),OP3_reused_readout=pin(probe_readout),
        OP3_overall_pass_claimed=False,OP3_cached_negative_unknown_retained=True,strict_boundary_and_saved_classifier_unchanged=True,used_CPU_tensor_negatives_rejected=rejected,
        original_program_rank32_G2_32Kcap_100schedule_unchanged=True,callback_stop2_replaced_by_fixed600_and_original100=True,framework_GPU_Docker_AP_queue_Git_model_tensor_calls=0,
        qualification='Sustained source-control and unchangedmetadata routing CPUproof only. Actual600 runtime/counters/energy/usefulMFU/32Koccupancy/quality unknown; proposed2400 cost requires freshkeeper authority and unchangedwarmup600 duration.',seconds=time.monotonic()-began)
    OUT.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(pin(OUT)))

if __name__=='__main__':main()
