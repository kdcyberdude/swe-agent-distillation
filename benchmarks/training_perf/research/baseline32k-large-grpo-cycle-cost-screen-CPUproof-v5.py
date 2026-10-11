"""Exercise inherited real controller startup on the native-wave worker5 routes."""
from types import CodeType, FunctionType
prior=__import__('baseline32k-large-grpo-cycle-cost-screen-CPUproof-v3')
replacements={
    'baseline32k-large-grpo-cycle-cost-screen-worker-v3':'baseline32k-large-grpo-cycle-cost-screen-worker-v5',
    'baseline32k-large-grpo-cycle-cost-screen-controller-v3':'baseline32k-large-grpo-cycle-cost-screen-controller-v5',
    'baseline32k-large-grpo-cycle-cost-screen-root-v3':'baseline32k-large-grpo-cycle-cost-screen-root-v5',
    'AP3_admission_fixture':'AP5_admission_fixture',
    'exact_ENTRY3_PREP3_AP3_WORKER3_private_namespace_routes':'exact_ENTRY5_PREP5_AP5_WORKER5_private_namespace_routes',
    'original_cost_controller_interface_CPUproof_v3':'original_cost_controller_interface_CPUproof_v5',
    'actual_worker3_source_loaded':'actual_worker5_source_loaded',
}
def routed(code):
    def value(item):
        if isinstance(item,CodeType):return routed(item)
        if isinstance(item,tuple):return tuple(value(part) for part in item)
        return replacements.get(item,item) if isinstance(item,str) else item
    return code.replace(co_consts=tuple(value(item) for item in code.co_consts))
# Existing controller proof also checks original screen/operation identity; the
# native-wave scope intentionally changes those. Replace only these assertions.
import ast,inspect
from contextlib import nullcontext

def parity_failure_receipt(worker):
    import json,tempfile,time
    from pathlib import Path
    from types import SimpleNamespace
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
    events=[]
    class Policy:
        training=True;lm_head=None;config=SimpleNamespace(final_logit_softcapping=30)
        def eval(self):self.training=False
        def train(self,value):self.training=value
        def __call__(self,ids):return ids
    torch=SimpleNamespace(tensor=lambda value,**kwargs:Value(value),long='long',int32='int32',float32='float32',
        no_grad=nullcontext,isfinite=lambda value:Value(1))
    dist=SimpleNamespace(ReduceOp=SimpleNamespace(MIN='MIN'),all_reduce=lambda value,**kwargs:events.append('reduce'))
    ns={'torch':torch,'dist':dist,'old':SimpleNamespace(resum=SimpleNamespace(selected_logprobs=lambda *args,**kwargs:Value([.3]))),'time':time}
    def retained_write(path,value):events.append('write');worker.write(path,value)
    receipt=FunctionType(worker.parity_receipt.__code__,dict(worker.parity_receipt.__globals__,write=retained_write),'parity_receipt')
    parity=FunctionType(worker.scoped_parity.__code__,dict(worker.scoped_parity.__globals__,parity_receipt=receipt),'scoped_parity')
    policy=Policy()
    with tempfile.TemporaryDirectory(prefix='baseline32k-parity-failure-') as temp:
        output=Path(temp)/'rank0.parity.json'
        try:parity(ns,policy,SimpleNamespace(input_ids=(1,2),action_mask=(False,True),old_logprobs=(None,0.)),True,'CPU_fixture',lambda policy:nullcontext(),output)
        except ValueError as error:assert 'Selected-call parity failed' in str(error)
        else:raise AssertionError('Original .02/.10 collective guard must reject .3')
        evidence=json.loads(output.read_text())
        assert evidence['mean_abs_error']==evidence['max_abs_error']==.3
        assert evidence['current_logprobs']==[.3] and evidence['behavior_logprobs']==[0.]
        assert evidence['local_selected_call_parity_passed'] is False and evidence['collective_qualification_unknown'] is True
    assert events==['reduce','write','reduce'] and policy.training is True

source=inspect.getsource(prior.main)
before="    assert worker.namespace['screen'] is worker.prior.namespace['screen']\n    assert worker.operation is worker.prior.operation and worker.validate_plan is worker.prior.validate_plan"
after="    assert worker.routed_screen.replace(worker.new_call,worker.call)==worker.screen_source\n    assert worker.routed_parity.replace(worker.new_signature,worker.signature).replace(worker.receipt,'')==worker.parity_source\n    assert worker.validate_plan.__code__ is worker.prior.validate_plan.__code__\n    assert worker.operation()['real_owner_ranks']==list(range(6)) and worker.operation()['real_call_count']==6"
assert source.count(before)==1 and source.replace(before,after).replace(after,before)==source
source=source.replace(before,after).replace("'require','read','write','sha'","'require','read','sha'")
source=source.replace("    assert worker.load is worker.prior.namespace['load']", "    assert worker.namespace['write'] is worker.write and worker.namespace['load'] is worker.load\n    resident=worker.load(worker.HERE/'baseline32k-large-grpo-cycle-resident-v2.py','proof_native_resident')\n    assert resident.__file__.endswith('resident-v3.py')")
source=source.replace("    original_path=HERE/", "    parity_failure_receipt(worker)\n    original_path=HERE/",1)
source=source.replace("        helper_read_write_sha_exercised_on_temporary_controller_config=True,", "        helper_read_write_sha_exercised_on_temporary_controller_config=True,\n        parity_evidence_retained_before_unchanged_collective_throw=True,")
namespace=dict(vars(prior),__file__=__file__,parity_failure_receipt=parity_failure_receipt)
exec(compile(ast.parse(source),__file__+':native_wave_scope_assertions','exec'),namespace)
main=FunctionType(routed(namespace['main'].__code__),namespace,'main')
if __name__=='__main__':main()
