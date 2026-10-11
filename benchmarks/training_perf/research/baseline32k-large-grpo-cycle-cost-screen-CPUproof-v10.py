"""Actual native RMS body/inverses, Q-only terminals and original controller prefix."""
import ast,copy,hashlib,inspect,json,math,os,resource,struct,sys,tempfile,time
from contextlib import nullcontext
from pathlib import Path
from types import CodeType,FunctionType,SimpleNamespace
prior=__import__('baseline32k-large-grpo-cycle-cost-screen-CPUproof-v6')

def head_Q_checks(worker):
    checks=[]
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
    actual_diagnostic=worker.selected_with_diagnostics
    def CPU_head_operands_stub(namespace,*args,evidence_output,**kwargs):
        result=namespace['old'].resum.selected_logprobs(*args,**kwargs)
        worker.write(Path(evidence_output).with_name('rank0.head.json'),{'CPU_stub':True,'GPU_numerical_qualified':False})
        return result
    worker.selected_with_diagnostics=CPU_head_operands_stub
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
            assert evidence['original_control6_parity']['sha256']==worker.sha(worker.CONTROL/'worker/rank0.parity.json')
            assert (output/'rank0.head.json').exists()
            assert evidence['mean_limit']==.02 and evidence['max_limit']==.10 and evidence['backward_steps']==0
            assert (output/'rank0.screen.json').exists() is passed
            if passed:
                screen=worker.read(output/'rank0.screen.json');assert screen['gradient_reduction'] is None and screen['partial_mean_gradient_norm_FP32'] is None and screen['backward_steps']==screen['optimizer_steps']==screen['complete_cycles']==0
            assert events==['MIN','MIN','raw_factory_closed','default_group_closed'] and active._active is None and policy.training is True
        checks.append('actual_Q_only_terminal_'+('success' if passed else 'numerical_rejection')+'_receipt_gate_cleanup_no_backward')
    worker.selected_with_diagnostics=actual_diagnostic
    assert worker.run.__code__ is worker.prior.run.__code__ and worker.main.__code__ is worker.prior.main.__code__
    checks.extend(reference_checks(worker))
    return checks

def reference_checks(worker):
    def bf16(value):
        bits=struct.unpack('<I',struct.pack('<f',value))[0];bits+=0x7fff+((bits>>16)&1)
        return struct.unpack('<f',struct.pack('<I',bits&0xffff0000))[0]
    class Matrix:
        def __init__(self,data,dtype='FP32'):
            self.dtype=dtype;self.data=[[bf16(x) if dtype=='BF16' else float(x) for x in row] for row in data];self.shape=(len(data),len(data[0]))
        def float(self):return Matrix(self.data)
        def to(self,dtype):return Matrix(self.data,dtype)
        def transpose(self,*args):return Matrix(list(map(list,zip(*self.data))),self.dtype)
        def __getitem__(self,key):return Matrix(self.data[key],self.dtype)
        def __truediv__(self,value):return Matrix([[x/value for x in row] for row in self.data],self.dtype)
        def __mul__(self,value):return Matrix([[x*value for x in row] for row in self.data],self.dtype)
    products=[]
    def mm(a,b):
        products.append((a.shape,b.shape))
        return Matrix([[sum(x*y for x,y in zip(row,column)) for column in zip(*b.data)] for row in a.data])
    def logsoftmax(value,**kwargs):
        outputs=[]
        for row in value.data:
            maximum=max(row);normalizer=maximum+math.log(sum(math.exp(x-maximum) for x in row))
            outputs.append([x-normalizer for x in row])
        return Matrix(outputs)
    torch=SimpleNamespace(bfloat16='BF16',mm=mm,cat=lambda values,dim:Matrix([sum((v.data[0] for v in values),[])]),
        tanh=lambda v:Matrix([[math.tanh(x) for x in row] for row in v.data],v.dtype),log_softmax=logsoftmax)
    state=Matrix([[1.25,-.5,2.,.125]],'BF16');weight=Matrix([[.25,1.,-.125,2.],[2.,-1.,.5,.25],[-.25,2.,1.,-.5],[.125,.25,2.,1.],[-2.,.5,-.25,1.]],'BF16')
    logits,softcap,native_q,smooth_q=worker.FP32_reference(torch,state,weight,30,2)
    expected=[sum(x*y for x,y in zip(state.data[0],row)) for row in weight.data]
    assert logits.data[0]==expected and products==[((1,4),(4,2)),((1,4),(4,2)),((1,4),(4,1))]
    assert abs(sum(math.exp(x) for x in native_q.data[0])-1)<1e-12 and abs(sum(math.exp(x) for x in smooth_q.data[0])-1)<1e-12
    assert worker.load is worker.prior.prior.load and worker.screen.__code__ is worker.prior.screen.__code__
    return ['actual_FP32_reference_body_tiled_partial_vocabulary_executed_small_scalar_operands','native_BF16_and_smooth_FP32_softcap_reductions_executed','original_control6_body_loader_and_no_backward_screen_reused']

setup_source=inspect.getsource(prior.setup_checks)
setup_source=setup_source.replace("    original=worker.prior.load(path,'CPU_original_unused_KV')","    original=worker.prior.prior.prior.load(path,'CPU_original_unused_KV')")
setup_source=setup_source.replace('    plan=copy.deepcopy(prep);',"    prep['operation']=worker.operation()\n    prep['cost'].update(queue_seconds=300,controller_seconds=280,worker_seconds=240)\n    prep['timeout_seconds']=300\n    plan=copy.deepcopy(prep);")
setup_source=setup_source.replace('    assert worker.screen is worker.prior.screen and worker.scoped_parity is worker.prior.scoped_parity\n    assert worker.canonical_first is worker.prior.canonical_first and worker.operation is worker.prior.operation',"    assert worker.canonical_first is worker.prior.canonical_first\n    checks.extend(head_Q_checks(worker))")
ns=dict(vars(prior),head_Q_checks=head_Q_checks,__file__=__file__)
exec(compile(ast.parse(setup_source),__file__+':actual_setup','exec'),ns)
source=prior.source.replace("    assert worker.routed_screen.replace(worker.new_call,worker.call)==worker.screen_source","    assert worker.inverse==worker.original_screen_source")
source=source.replace('    parity_failure_receipt(worker)\n','')
source=source.replace('    assert worker.validate_plan.__code__ is worker.prior.validate_plan.__code__',"    assert worker.validate_plan.__code__.replace(co_consts=worker.prior.validate_plan.__code__.co_consts)==worker.prior.validate_plan.__code__")
source=source.replace("    assert worker.routed_parity.replace(worker.new_signature,worker.signature).replace(worker.receipt,'')==worker.parity_source","    assert worker.original_scoped.__code__ is worker.prior.scoped_parity.__code__")
source=source.replace('        temporary_files_removed=True,',"        Q_only_head_ablation=True,backward_steps=0,gradient_AVG_executed=False,\n        exact_tiled_FP32_reference_source_body_executed_with_small_scalar_fixture_only=True,\n        tensor_numerical_or_highprecision_reference_qualified=False,\n        actual_Q_success_and_rejection_terminal_metadata_proved=True,\n        temporary_files_removed=True,")
ns.update(prior.ns,setup_checks=ns['setup_checks'],head_Q_checks=head_Q_checks,__file__=__file__)
exec(compile(ast.parse(source),__file__+':actual_controller','exec'),ns)
def route(code):
    def item(value):
        if isinstance(value,CodeType):return route(value)
        if isinstance(value,tuple):return tuple(item(part) for part in value)
        return value.replace('cost-screen-worker-v6','cost-screen-worker-v10').replace('cost-screen-controller-v6','cost-screen-controller-v10').replace('cost-screen-root-v6','cost-screen-root-v10').replace('AP6_admission_fixture','AP10_admission_fixture').replace('ENTRY6_PREP6_AP6_WORKER6','ENTRY10_PREP10_AP10_WORKER10').replace('CPUproof_v6','CPUproof_v10').replace('actual_worker6_source_loaded','actual_worker10_source_loaded') if isinstance(value,str) else value
    return code.replace(co_consts=tuple(item(value) for value in code.co_consts))
main=FunctionType(route(prior.route(prior.prior.routed(ns['main'].__code__))),ns,'main')
if __name__=='__main__':main()
