"""Default-off native GRPO head/torch.func composition and residency-instrumentation probe."""
import argparse,ast,builtins,hashlib,importlib.util,json,math,os,signal,sys,time,traceback,types
from pathlib import Path
GPU_UUID='GPU-ef79a5da-b848-4f9d-0757-fef2c475b445'
OUTPUT=Path('/output/reference.json');GENERATED=Path('/input/generated-trainer.py')
GUARD=Path('/input/residency-guard.py');OLD=Path('/input/worker6.py');BASIS=Path('/input/head-operation-worker.py')
MANIFEST=Path('/input/source-manifest.json')
TOLERANCES=dict(logp_max_abs=.02,logp_relative_L2=.002,loss_max_abs=.002,loss_relative_L2=.01,input_gradient_max_abs=.0001,input_gradient_relative_L2=.03)
MAX_SECONDS=240;MAX_OUTPUT=32*2**20;MAX_VRAM=2*2**30

def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

def native_functions(text,torch,options):
    """Compile full pinned text only; instantiate original native code objects without module execution."""
    full=compile(text,str(GENERATED),'exec',dont_inherit=True)
    def child(code,name):
        values=[x for x in code.co_consts if isinstance(x,types.CodeType) and x.co_name==name]
        assert len(values)==1,(name,len(values));return values[0]
    module=types.ModuleType('_bounded_native_func_composition');sys.modules[module.__name__]=module
    scope=vars(module);scope.update(__builtins__=builtins.__dict__,torch=torch,math=math,os=os,torch_compile_options=options)
    def fn(code):
        assert not code.co_freevars;return types.FunctionType(code,scope,code.co_name)
    head=fn(child(full,'chunked_hidden_states_selective_log_softmax'));loss=fn(child(full,'grpo_compute_loss'));scope['grpo_compute_loss']=loss
    cls=child(full,'UnslothEfficientGRPO');forward=fn(child(cls,'forward'));backward=fn(child(cls,'backward'))
    return head,loss,forward,backward

def run():
    assert os.environ.get('BASELINE32K_UNSLOTH_E2B_FUNC_RESIDENCY_OP3_ROOT_ALLOWED')=='1'
    assert os.environ.get('NVIDIA_VISIBLE_DEVICES')==os.environ.get('CUDA_VISIBLE_DEVICES')==GPU_UUID
    expected=[int(x) for x in os.environ['BASELINE32K_EXPECTED_CPU_IDS'].split(',')]
    assert len(expected)==len(set(expected))==4 and set(expected)<=set(range(26)) and os.sched_getaffinity(0)==set(expected)
    assert not OUTPUT.exists();began=time.monotonic();torch=None;prior=None
    result=dict(schema='baseline32k_unsloth_E2B_func_residency_operation_actual_v3',closed=False,passed=False,stage='source_gate',cases=[],negative_cases=[],graphs=[],
        declared_tolerances=TOLERANCES,CPU_float_exception_admitted=False,MFU=None,HBM_bandwidth=None,PCIe_bandwidth=None,board_energy=None,
        qualification='Composed primitive instrumentation/gradient semantics only; no fullmodel/32K/performance/training-quality qualification.')
    def publish():
        raw=(json.dumps(result,indent=2,allow_nan=False)+'\n').encode();assert len(raw)<MAX_OUTPUT
        tmp=OUTPUT.with_suffix('.tmp');tmp.write_bytes(raw);tmp.replace(OUTPUT)
    def timeout(*_):raise TimeoutError('Native composed operation240s bound')
    previous={sig:signal.signal(sig,timeout) for sig in (signal.SIGALRM,signal.SIGINT,signal.SIGTERM)}
    signal.alarm(MAX_SECONDS);publish()
    try:
        pins=json.loads(MANIFEST.read_text());assert pins['schema']=='baseline32k_unsloth_E2B_func_residency_source_v3'
        for key,path in [('generated_sha256',GENERATED),('guard_snapshot_sha256',GUARD),('worker6_sha256',OLD),('head_operation_worker_sha256',BASIS)]:assert digest(path)==pins[key],key
        gt=ast.parse(GUARD.read_text());gn=[next(n for n in gt.body if isinstance(n,ast.FunctionDef) and n.name==k) for k in ('activation_guard','functional_cuda_boundary','functional_forward_with_guard','functional_backward_with_guard')]
        assert hashlib.sha256(ast.dump(ast.Module(body=gn,type_ignores=[]),include_attributes=False).encode()).hexdigest()==pins['guard_helper_AST_sha256']
        guard=load(GUARD,'_exact_residency7');old=load(OLD,'_frozen_residency6');basis=load(BASIS,'_frozen_head_operation2')
        result['runtime_identity']=old.runtime_gate();result['source_manifest']=pins
        result['OP2_control_evidence']=json.loads(Path('/input/head-operation-readout.json').read_text())['significant_control_outlier']
        assert digest(Path('/input/head-operation-readout.json'))==pins['head_operation_readout_sha256']
        import unsloth
        import torch
        from unsloth_zoo.temporary_patches.common import _maybe_compile,UNSLOTH_COMPILE_DISABLE,UNSLOTH_COMPILE_DISABLE_PARTIAL
        from unsloth_zoo.temporary_patches.utils import eager_fallback_state
        assert not UNSLOTH_COMPILE_DISABLE and not UNSLOTH_COMPILE_DISABLE_PARTIAL
        assert os.environ.get('UNSLOTH_GRPO_MAX_ROWS_PER_CHUNK','0')=='0'
        assert torch.cuda.device_count()==1 and torch.cuda.get_device_capability(0)==(8,9)
        prior=torch._dynamo.config.specialize_float;assert prior is False
        def hook_snapshot(label):
            result.setdefault('saved_hook_disabled_message_snapshots',[]).append(dict(label=label,message=torch._C._autograd._saved_tensors_hooks_get_disabled_error_message()))
        hook_snapshot('before_native_function_construction')
        options,node=basis.selected_nodes(GENERATED.read_text());scope=dict(torch=torch,os=os)
        exec(compile(ast.Module(body=[options],type_ignores=[]),'<original native compile options>','exec'),scope)
        eager,reference_loss,native_forward,native_backward=native_functions(GENERATED.read_text(),torch,scope['torch_compile_options'])
        try:
            torch._dynamo.config.specialize_float=True
            compiled=_maybe_compile(dynamic=True,fullgraph=True,options=scope['torch_compile_options'])(eager)
        finally:torch._dynamo.config.specialize_float=prior
        def specialized(*args):
            previous=torch._dynamo.config.specialize_float;assert previous is False
            try:torch._dynamo.config.specialize_float=True;return compiled(*args)
            finally:torch._dynamo.config.specialize_float=previous
        row=None
        def forward(ctx,*args):return guard.functional_forward_with_guard(torch,native_forward,ctx,args,{},row)
        def backward(ctx,*args):return guard.functional_backward_with_guard(torch,native_backward,ctx,args,{},row)
        composed=type('BoundedOriginalUnslothEfficientGRPO',(torch.autograd.Function,),dict(forward=staticmethod(forward),backward=staticmethod(backward)))
        original=type('BoundedOriginalControlGRPO',(torch.autograd.Function,),dict(forward=staticmethod(native_forward),backward=staticmethod(native_backward)))
        kwargs=dict(loss_type='bnpo',epsilon_low=.2,epsilon_high=.28,delta=1.5,importance_sampling_level='token',
            current_gradient_accumulation_steps=2,steps_per_generation=2,num_processes=1,use_vllm=False,use_bias_correction_kl=False)
        result['objective']=dict(kwargs,beta=.001,old_logps=None,sampling_per_token_logps=None,scaler=None,n_chunks=1,upstream_scale=None)
        torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
        def boundary(values,label):guard.functional_cuda_boundary(torch,values,row,label)
        for width in (1536,5376):
            torch.manual_seed(3407);torch.cuda.manual_seed_all(3407)
            hidden=torch.randn((2,16,width),device='cuda',dtype=torch.bfloat16);head=torch.randn((512,width),device='cuda',dtype=torch.bfloat16)*.02
            index=torch.randint(0,512,(2,16),device='cuda');mask=torch.ones((2,16),device='cuda',dtype=torch.float32);mask[1,-3:]=0
            advantage=torch.tensor([.7,-.7],device='cuda',dtype=torch.float32)
            # Bounded verification input copies only; never a training relay.
            cpu_hidden=hidden.detach().cpu();cpu_head=head.detach().cpu();cpu_index=index.cpu();cpu_mask=mask.cpu();cpu_adv=advantage.cpu()
            x64=cpu_hidden.to(torch.float64).requires_grad_(True);w64=cpu_head.to(torch.float64)
            logits=x64@w64.t();logits=30*torch.tanh(logits/30)
            p64=torch.gather(logits,-1,cpu_index.unsqueeze(-1)).squeeze(-1)-torch.logsumexp(logits,-1)
            ref_cpu=(p64.detach()+.05).to(torch.float32);ref=ref_cpu.to('cuda')
            objective=dict(kwargs,num_items_in_batch=int(cpu_mask.sum()))
            loss64=reference_loss(ref_cpu.to(torch.float64),p64,None,None,cpu_index,cpu_mask,.001,cpu_adv.to(torch.float64),**objective)[0]
            loss64.backward();grad64=x64.grad.detach()
            if width==1536:
                values=torch.zeros((2,16),device='cuda',dtype=torch.float32,requires_grad=True)
                negative_inputs=(values,ref,head,index,mask,advantage,objective)
            for name,function in [('eager_head_native_composition',eager),('specialized_head_native_composition',specialized)]:
                row=dict(case=name,hidden_width=width,hidden_shape=[2,16,width],head_shape=[512,width],saved_tensor_devices={},returned=False,backward_completed=False,
                    scope='Exact native head and UnslothEfficientGRPO/torch.func composition; guarded model/head saves and functional CUDA boundaries; opaque compiled interior residency unknown.')
                result['cases'].append(row);x=hidden.detach().clone().requires_grad_(True)
                try:
                    hook_snapshot(str(width)+':'+name+':before_head_guard')
                    # Strict original hook only while head builds its graph; popped before torch.func.
                    with guard.activation_guard(torch,row):p=function(x,head,index,4,0.,0.,30.,1.,0)
                    boundary([p,ref,head,index,mask,advantage],'composed_inputs')
                    outputs=composed.apply(p,None,ref,None,head,index,mask,advantage,.001,None,1,objective,None)
                    row['returned']=True;boundary(outputs,'composed_outputs');outputs[0].backward();boundary([x.grad],'hidden_gradient')
                    row['backward_completed']=True;row['finite']=bool(torch.isfinite(outputs[0]).all() and torch.isfinite(x.grad).all())
                    # Explicit numerical comparisons after computational guard contexts.
                    row['logp_error']=basis.error_metrics(torch,p.detach().cpu(),p64.detach(),TOLERANCES['logp_max_abs'],TOLERANCES['logp_relative_L2'])
                    row['loss_error']=basis.error_metrics(torch,outputs[0].detach().cpu(),loss64.detach(),TOLERANCES['loss_max_abs'],TOLERANCES['loss_relative_L2'])
                    row['input_gradient_error']=basis.error_metrics(torch,x.grad.detach().cpu(),grad64,TOLERANCES['input_gradient_max_abs'],TOLERANCES['input_gradient_relative_L2'])
                    row['predeclared_limits_passed']=all(row[k]['passed'] for k in ('logp_error','loss_error','input_gradient_error'))
                    row['head_fallback_registry']=eager_fallback_state()
                    if name.startswith('specialized'):
                        row['head_fallback_state']=dict(compiled._unsloth_compiled_func._unsloth_fallback_state)
                        assert not row['head_fallback_state']['eager'] and not row['head_fallback_state']['pending_eager'] and row['head_fallback_state']['compiler_off'] is False
                    row['maximum_Torch_allocated_bytes']=torch.cuda.max_memory_allocated();assert row['maximum_Torch_allocated_bytes']<=MAX_VRAM
                except Exception as error:row.update(error=type(error).__name__+': '+str(error),traceback=traceback.format_exc()[-16384:])
                hook_snapshot(str(width)+':'+name+':after_case')
                torch.cuda.synchronize();publish()
            del hidden,head,x
        hook_snapshot('after_all_four_positive_attempts')
        row=dict(case='CPUfloat_functional_boundary_negative');result['negative_cases'].append(row)
        try:boundary([torch.ones(1,device='cpu',dtype=torch.float32)],'intentional_CPUfloat_negative')
        except AssertionError:row['expected_rejection']=True
        else:row['expected_rejection']=False
        row=dict(case='D2H_functional_boundary_negative');result['negative_cases'].append(row)
        try:boundary([torch.ones(1,device='cuda',dtype=torch.float32).cpu()],'intentional_D2H_negative')
        except AssertionError:row['expected_rejection']=True
        else:row['expected_rejection']=False
        hook_snapshot('before_original_outer_savedhooks_negative')
        values,ref,head,index,mask,advantage,objective=negative_inputs
        row=dict(case='original_outer_savedhooks_incompatibility',hidden_width=1536,saved_tensor_devices={});result['negative_cases'].append(row)
        try:
            with old.activation_guard(torch,row):original.apply(values,None,ref,None,head,index,mask,advantage,.001,None,1,objective,None)
        except Exception as error:
            row['error']=type(error).__name__+': '+str(error);row['expected_rejection']=('saved tensor hooks' in str(error))
        else:
            row['expected_rejection']=None;row['status']='UNKNOWN_cached_native_path_did_not_raise'
        finally:hook_snapshot('after_original_outer_savedhooks_negative')
        publish()
        result['stage']='complete'
        result['candidate_composed_operation_passed']=all(r.get('returned') and r.get('backward_completed') and r.get('finite') and r.get('predeclared_limits_passed') and not r.get('error') for r in result['cases'] if r['case'].startswith('specialized'))
        result['all_controls_numerically_passed']=all(r.get('predeclared_limits_passed') for r in result['cases'])
        result['candidate_compatibility_success']=result['candidate_composed_operation_passed'] and all(r.get('expected_rejection') for r in result['negative_cases'])
        result['passed']=result['candidate_compatibility_success'] and result['all_controls_numerically_passed']
        result['wholepipeline_quality_or_residency_qualified']=False
        result['OP2_overall_failure_retained']=True
    except Exception as error:result.update(error=type(error).__name__+': '+str(error),traceback=traceback.format_exc()[-16384:])
    finally:
        if torch is not None and prior is not None:torch._dynamo.config.specialize_float=prior
        signal.alarm(0)
        for sig,handler in previous.items():signal.signal(sig,handler)
        result.update(closed=True,seconds=time.monotonic()-began);publish()
    return 0 if result['passed'] else 1
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--inside',action='store_true')
    if parser.parse_args().inside:raise SystemExit(run())
    print('{"default_off":true,"framework_GPU_Docker_calls":0,"model_payload_reads":0}')
