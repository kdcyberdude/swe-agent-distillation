"""Actual native RMS body/inverses, Q-only terminals and original controller prefix."""
import ast,copy,hashlib,inspect,json,math,os,resource,struct,sys,tempfile,time
from contextlib import nullcontext
from pathlib import Path
from types import CodeType,FunctionType,SimpleNamespace
prior=__import__('baseline32k-large-grpo-cycle-cost-screen-CPUproof-v6')

def norm_Q_checks(worker):
    checks=[]
    module=worker.load(worker.HERE/'grpo-fullcycle-root-default-20261011-norm-retirement-v1.py','CPU_native_IR_norm9')
    assert module.revised_create_source.replace(module.after_norm_call,module.before_norm_call).replace(module.Q_guard,'')==module.original_create_source
    source=worker.NATIVE_IR.read_text();tree=ast.parse(source)
    rms=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='rms_norm')
    fused=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='fused_add_rms_norm')
    assert 'x = x.to(weight.dtype) * weight' in ast.unparse(rms)
    assert 'x_residual = x.to(orig_dtype)' in ast.unparse(fused)
    actor=worker.read(worker.ACTOR);argv=actor['actor_argv']
    assert json.loads(argv[argv.index('--kernel-config')+1])['ir_op_priority']=={'rms_norm':['native'],'fused_add_rms_norm':['native']}
    assert '--hf-overrides' not in argv
    # No tensor/framework: execute the actual copied native body using scalar
    # operands with explicit BF16 cast diagnostics; this is a semantic fixture.
    def bf16(value):
        bits=struct.unpack('<I',struct.pack('<f',value))[0];bits+=0x7fff+((bits>>16)&1)
        return struct.unpack('<f',struct.pack('<I',bits&0xffff0000))[0]
    class Scalar:
        is_cuda=True;requires_grad=False;device='CPU_semantic_fixture'
        def __init__(self,values,shape,dtype='BF16'):self.values=list(values);self.shape=shape;self.dtype=dtype;self.ndim=len(shape)
        def to(self,dtype):return Scalar([bf16(x) for x in self.values] if dtype=='BF16' else self.values,self.shape,dtype)
        def pow(self,n):return Scalar([x**n for x in self.values],self.shape,self.dtype)
        def mean(self,**kwargs):
            width=self.shape[-1];return Scalar([sum(self.values[i:i+width])/width for i in range(0,len(self.values),width)],(*self.shape[:-1],1),self.dtype)
        def __add__(self,value):return Scalar([x+value for x in self.values],self.shape,self.dtype)
        def __mul__(self,other):
            values=[other]*len(self.values) if isinstance(other,(int,float)) else [other.values[i//self.shape[-1] if other.shape[-1]==1 else i%len(other.values)] for i in range(len(self.values))]
            return Scalar([x*y for x,y in zip(self.values,values)],self.shape,self.dtype)
        def __getitem__(self,key):return self
        def copy_(self,value):self.values=value.values;return self
    class AutoFunction:
        @classmethod
        def apply(cls,*args):return cls.forward(SimpleNamespace(needs_input_grad=(False,False,False,False)),*args)
    mode=SimpleNamespace(grad=False)
    torch=SimpleNamespace(float32='FP32',bfloat16='BF16',is_grad_enabled=lambda:mode.grad,
        autograd=SimpleNamespace(Function=AutoFunction),rsqrt=lambda value:Scalar([1/math.sqrt(x) for x in value.values],value.shape,value.dtype),
        empty=lambda shape,**kwargs:Scalar([0.]*math.prod(shape),shape,kwargs['dtype']))
    original=SimpleNamespace(__name__='qat_actor_eager_native_norm_forward_v2',TOKEN_CHUNK=1024,clear_native_marlin_gpu_cache=lambda:None,
        eager_norm_fixed=lambda *args:(_ for _ in ()).throw(AssertionError('Original C norm must not execute in Q ablation')))
    inputs=Scalar([bf16(x) for x in (1.1,-.7,.2,2.3)],(1,2,2));weight=Scalar([bf16(.81),bf16(1.19)],(2,))
    forward=module.create(torch,original,enabled=True)
    expected=[]
    for start in range(0,4,2):
        denominator=math.sqrt(sum(x*x for x in inputs.values[start:start+2])/2+1e-6)
        expected.extend(bf16(bf16(x/denominator)*weight.values[i]) for i,x in enumerate(inputs.values[start:start+2]))
    for with_scale in (True,False):
        target=SimpleNamespace(weight=weight,with_scale=with_scale,_actor_eager_norm_stem='CPU_semantic_fixture',eps=1e-6)
        output=forward(target,inputs)
        assert output.values==(expected if with_scale else [bf16(x/math.sqrt(sum(y*y for y in inputs.values[(i//2)*2:(i//2)*2+2])/2+1e-6)) for i,x in enumerate(inputs.values)])
        checks.append('actual_native_IR_'+('weighted_preweight_BF16_cast' if with_scale else 'weightless_V_FP32_rsqrt')+'_body_executed_with_scalar_fixture')
    mode.grad=True
    try:forward(target,inputs)
    except ValueError:checks.append('actual_native_IR_training_forward_rejected')
    else:raise AssertionError('No unqualified training-forward/VJP entry')
    mode.grad=False;inputs.requires_grad=True
    forward(target,inputs)
    checks.append('actual_native_IR_requires_grad_input_allowed_only_with_grad_mode_disabled')
    mode.grad=True
    try:forward(target,inputs)
    except ValueError:checks.append('actual_native_IR_requires_grad_input_and_grad_enabled_rejected')
    else:raise AssertionError('No backward allowed')
    mode.grad=False
    semantic=worker.read(worker.HERE/'baseline32k-large-grpo-no-grad-input-flag-CPUproof-v1.json')
    assert semantic['passed'] and semantic['input_requires_grad'] and semantic['view_requires_grad'] and not semantic['operation_requires_grad'] and not semantic['custom_requires_grad'] and semantic['custom_grad_fn'] is None and semantic['backward_calls']==0 and not semantic['GPU_initialized']
    hooks=ast.parse((worker.ROOT/'benchmarks/.venv/lib/python3.12/site-packages/transformers/modeling_utils.py').read_text())
    hook=next(n for n in ast.walk(hooks) if isinstance(n,ast.FunctionDef) and n.name=='make_inputs_require_grads')
    assert ast.unparse(hook.body[0])=='output.requires_grad_(True)'
    checks.append('actual_CPU_Torch_no_grad_flag_semantics_and_original_embedding_hook_source_pinned')
    checks.append('native_fused_residual_unrounded_input_source_pinned_not_replaced')
    # Both actual Q-only terminal paths execute the exact source tail. Only
    # model/tensor operands and distributed operations are CPU stubs.
    class Value:
        def __init__(self,value):self.value=value
        def unsqueeze(self,*args):return self
        def squeeze(self,*args):return self
        def float(self):return self
        def double(self):return self
        def cpu(self):return self
        def to(self,**kwargs):return self
        def tolist(self):return self.value
        def all(self):return Value(1)
        def item(self):return self.value
        def abs(self):return Value([abs(v) for v in self.value])
        def mean(self):return sum(self.value)/len(self.value)
        def max(self):return max(self.value)
        def __len__(self):return len(self.value)
        def __and__(self,other):return Value(self.value & other.value)
        def __sub__(self,other):return Value([a-b for a,b in zip(self.value,other.value)])
    control=worker.read(worker.CONTROL/'worker/rank0.parity.json');positions=control['positions'];behavior=control['behavior_logprobs']
    class Policy:
        training=True;lm_head=None;config=SimpleNamespace(final_logit_softcapping=30)
        def eval(self):self.training=False
        def train(self,value):self.training=value
        def __call__(self,ids):return ids
    function=ast.parse(worker.source).body[0];outer=next(n for n in function.body if isinstance(n,ast.Try));first=next(i for i,n in enumerate(outer.body) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='previous' for t in n.targets))
    tail=ast.FunctionDef(name='Q_terminal',args=ast.arguments(posonlyargs=[],args=[],kwonlyargs=[],kw_defaults=[],defaults=[]),
        body=[ast.Try(body=outer.body[first:],handlers=[],orelse=[],finalbody=outer.finalbody)],decorator_list=[])
    assert not any(isinstance(n,ast.Attribute) and n.attr in ('backward','gradient_mean_allreduce','zero_grad') for n in ast.walk(tail))
    for passed in (True,False):
        events=[];policy=Policy();active=SimpleNamespace(_active=None)
        candidates=behavior if passed else control['current_logprobs']
        tensor=SimpleNamespace(tensor=lambda value,**kwargs:Value(value),long='long',int32='int32',float32='FP32',
            no_grad=nullcontext,isfinite=lambda value:Value(1),cuda=SimpleNamespace(synchronize=lambda device:None))
        dist=SimpleNamespace(ReduceOp=SimpleNamespace(MIN='MIN'),all_reduce=lambda *args,**kwargs:events.append('MIN'),destroy_process_group=lambda:events.append('default_group_closed'))
        rollout=SimpleNamespace(task_id='requests_7505',rollout_id='CPU_original_scope_fixture');segment=SimpleNamespace(input_ids=tuple(range(1463)),action_mask=tuple(i in positions for i in range(1463)),old_logprobs=tuple(behavior[positions.index(i)] if i in positions else None for i in range(1463)),resum_segment_index=0)
        ns=dict(torch=tensor,dist=dist,time=time,adapter_checksum=lambda value:'same',old=SimpleNamespace(resum=SimpleNamespace(
            selected_logprobs=lambda *args,**kwargs:Value(candidates),adapter_state=lambda policy:None),frozen_base_fingerprints=lambda policy:'same'),
            _GROUP={'calls':128,'actions':93395,'interval_count':6,'denominators':{('requests_7505',rollout.rollout_id,0):10401}})
        with tempfile.TemporaryDirectory(prefix='baseline32k-norm-Qterminal-') as temporary:
            output=Path(temporary);values=dict(worker.screen.__globals__,namespace=ns,torch=tensor,dist=dist,old=ns['old'],
                policy=policy,modules=SimpleNamespace(resident=active),runtime_factory=SimpleNamespace(execution=lambda policy:nullcontext(),close=lambda:events.append('raw_factory_closed')),
                description={'parallel_wave_index':0,'original_flat_segment_index':0,'real_segment':True},segment=segment,real=True,device='CPU_fixture',before='same',base_before='same',
                output=output,rank=0,identity={'CPU_fixture':True},rollout=rollout,rollouts=[rollout],advantages={('requests_7505',rollout.rollout_id):math.sqrt(2)},advantage=math.sqrt(2))
            exec(compile(ast.fix_missing_locations(ast.Module(body=[tail],type_ignores=[])),__file__+':actual_Q_terminal_tail','exec'),values)
            try:values['Q_terminal']()
            except ValueError as error:assert not passed and 'Selected-call parity failed' in str(error)
            else:assert passed
            evidence=worker.read(output/'rank0.parity.json');assert evidence['local_selected_call_parity_passed'] is passed
            assert evidence['original_control_cost6']['sha256']==worker.sha(worker.CONTROL/'worker/rank0.parity.json')
            assert evidence['mean_limit']==.02 and evidence['max_limit']==.10 and evidence['backward_steps']==0
            assert (output/'rank0.screen.json').exists() is passed
            if passed:
                screen=worker.read(output/'rank0.screen.json');assert screen['gradient_reduction'] is None and screen['partial_mean_gradient_norm_FP32'] is None and screen['backward_steps']==screen['optimizer_steps']==screen['complete_cycles']==0
            assert events==['MIN','MIN','raw_factory_closed','default_group_closed'] and active._active is None and policy.training is True
        checks.append('actual_Q_only_terminal_'+('success' if passed else 'numerical_rejection')+'_receipt_gate_cleanup_no_backward')
    assert worker.run.__code__ is worker.prior.run.__code__ and worker.main.__code__ is worker.prior.main.__code__
    return checks

setup_source=inspect.getsource(prior.setup_checks)
setup_source=setup_source.replace("    original=worker.prior.load(path,'CPU_original_unused_KV')","    original=worker.prior.prior.load(path,'CPU_original_unused_KV')")
setup_source=setup_source.replace('    plan=copy.deepcopy(prep);',"    prep['operation']=worker.operation()\n    prep['cost'].update(queue_seconds=300,controller_seconds=280,worker_seconds=240)\n    prep['timeout_seconds']=300\n    plan=copy.deepcopy(prep);")
setup_source=setup_source.replace('    assert worker.screen is worker.prior.screen and worker.scoped_parity is worker.prior.scoped_parity\n    assert worker.canonical_first is worker.prior.canonical_first and worker.operation is worker.prior.operation',"    assert worker.canonical_first is worker.prior.canonical_first\n    checks.extend(norm_Q_checks(worker))")
ns=dict(vars(prior),norm_Q_checks=norm_Q_checks,__file__=__file__)
exec(compile(ast.parse(setup_source),__file__+':actual_setup','exec'),ns)
source=prior.source.replace("    assert worker.routed_screen.replace(worker.new_call,worker.call)==worker.screen_source","    assert worker.inverse==worker.original_screen_source")
source=source.replace('    parity_failure_receipt(worker)\n','')
source=source.replace('    assert worker.validate_plan.__code__ is worker.prior.validate_plan.__code__',"    assert worker.validate_plan.__code__.replace(co_consts=worker.prior.validate_plan.__code__.co_consts)==worker.prior.validate_plan.__code__")
source=source.replace("    assert worker.routed_parity.replace(worker.new_signature,worker.signature).replace(worker.receipt,'')==worker.parity_source","    assert worker.scoped_parity.__code__ is worker.prior.scoped_parity.__code__")
source=source.replace('        temporary_files_removed=True,',"        Q_only_norm_ablation=True,backward_steps=0,gradient_AVG_executed=False,\n        exact_native_IR_source_body_executed_with_scalar_fixture_only=True,\n        tensor_numerical_or_highprecision_reference_qualified=False,\n        actual_Q_success_and_rejection_terminal_metadata_proved=True,\n        temporary_files_removed=True,")
ns.update(prior.ns,setup_checks=ns['setup_checks'],norm_Q_checks=norm_Q_checks,__file__=__file__)
exec(compile(ast.parse(source),__file__+':actual_controller','exec'),ns)
def route(code):
    def item(value):
        if isinstance(value,CodeType):return route(value)
        if isinstance(value,tuple):return tuple(item(part) for part in value)
        return value.replace('cost-screen-worker-v6','cost-screen-worker-v9').replace('cost-screen-controller-v6','cost-screen-controller-v9').replace('cost-screen-root-v6','cost-screen-root-v9').replace('AP6_admission_fixture','AP9_admission_fixture').replace('ENTRY6_PREP6_AP6_WORKER6','ENTRY9_PREP9_AP9_WORKER9').replace('CPUproof_v6','CPUproof_v9').replace('actual_worker6_source_loaded','actual_worker9_source_loaded') if isinstance(value,str) else value
    return code.replace(co_consts=tuple(item(value) for value in code.co_consts))
main=FunctionType(route(prior.route(prior.prior.routed(ns['main'].__code__))),ns,'main')
if __name__=='__main__':main()
