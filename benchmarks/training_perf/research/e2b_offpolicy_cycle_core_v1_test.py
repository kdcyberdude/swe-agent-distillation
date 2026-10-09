"""Focused stdlib-only protocol seams; no model/Torch/GPU or quality evidence."""
import ast
import contextlib
import copy
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import resource
import sys
import time
import types
import unittest
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
CORE=HERE/'e2b_offpolicy_cycle_core_v1.py'
spec=importlib.util.spec_from_file_location('offpolicy_core_test',CORE)
core=importlib.util.module_from_spec(spec);spec.loader.exec_module(core)
OBJECTIVE=core.ROOT/'benchmarks/resum_training.py'
# Dataclasses/schedule are pure original source, imported without framework.
spec=importlib.util.spec_from_file_location('original_objective_test',OBJECTIVE)
objective=importlib.util.module_from_spec(spec);sys.modules[spec.name]=objective;spec.loader.exec_module(objective)


def rows(reward=lambda i:float(i==0),actions=1):
    segment=lambda:objective.Segment((0,*range(1,actions+1)),(False,*(True,)*actions),(None,*(-2.,)*actions))
    return [objective.Rollout('CPU_UNIT_TASK',f'CPU_UNIT_{i}','unit',core.MODEL,'bf16','c'*64,'b'*64,
        reward(i),'grader:CPU_UNIT_ONLY',(segment(),)) for i in range(6)]


def diagnostic(rollout,advantage=1.,ratios=(.7,1.,1.3)):
    q=[-2.]*len(ratios);p=[core._f32(-2.+math.log(r)) for r in ratios]
    delta=[core._f32(x-y) for x,y in zip(p,q)];ratio=[core._f32(math.exp(x)) for x in delta]
    return core._segment_diagnostic(p,q,delta,ratio,rollout=rollout,segment=rollout.segments[0],
        advantage=advantage,denominator=len(p)*2,intervals=6)


class Dual:
    """One selected action's scalar derivative, for original objective AST."""
    ndim=1
    def __init__(self,value,derivative=0.):self.value,self.derivative=value,derivative
    def float(self):return self
    def __sub__(self,other):return Dual(self.value-other.value,self.derivative-other.derivative)
    def clamp(self,lo,hi):return Dual(min(max(self.value,lo),hi),self.derivative if lo<self.value<hi else 0.)
    def __mul__(self,other):return Dual(self.value*other,self.derivative*other)
    def sum(self):return self
    def __neg__(self):return Dual(-self.value,-self.derivative)
    def __truediv__(self,other):return Dual(self.value/other,self.derivative/other)


def dual_torch():
    def minimum(x,y):
        if x.value<y.value:return x
        if y.value<x.value:return y
        return Dual(x.value,(x.derivative+y.derivative)/2)
    return types.SimpleNamespace(exp=lambda x:Dual(math.exp(x.value),math.exp(x.value)*x.derivative),minimum=minimum)


class Tensor:
    """Small audit-only tensor protocol; no actual framework execution."""
    def __init__(self,value):self.value=value
    @property
    def ndim(self):return int(isinstance(self.value,list))
    def float(self):return self
    def double(self):return self
    def detach(self):return self
    def cpu(self):return self
    def tolist(self):return self.value
    def numel(self):return len(self.value) if isinstance(self.value,list) else 1
    def _op(self,other,op):
        other=other.value if isinstance(other,Tensor) else other
        if isinstance(self.value,list):return Tensor([op(v,other[i] if isinstance(other,list) else other) for i,v in enumerate(self.value)])
        return Tensor(op(self.value,other))
    def __sub__(self,other):return self._op(other,lambda a,b:a-b)
    def __add__(self,other):return self._op(other,lambda a,b:a+b)
    def __truediv__(self,other):return self._op(other,lambda a,b:a/b)
    def __getitem__(self,index):return Tensor(self.value[index])
    def __float__(self):return float(self.value)
    def __int__(self):return int(self.value)
    def __bool__(self):return bool(self.value)
    def abs(self):return self._op(0,lambda a,b:abs(a))
    def clamp(self,lo,hi):return self._op(0,lambda a,b:min(max(a,lo),hi))
    def sum(self):return Tensor(sum(self.value))
    def max(self):return Tensor(max(self.value))
    def all(self):return Tensor(all(self.value) if isinstance(self.value,list) else bool(self.value))
    def new_tensor(self,value):return Tensor(value)
    def new_zeros(self,shape):return Tensor(0. if shape==() else [0.]*shape)


class AdamW:
    def __init__(self):self.param_groups=[{'lr':1e-5}];self.steps=0;self.zeros=0;self.state={}
    def zero_grad(self,**kw):self.zeros+=1
    def step(self):self.steps+=1


class Policy:
    training=True
    def __init__(self):self.param=types.SimpleNamespace(requires_grad=True,device='cpu',grad=None);self.zeros=0
    def parameters(self):return iter([self.param])
    def eval(self):self.training=False
    def train(self,value):self.training=value
    def zero_grad(self,**kwargs):self.zeros+=1


def audit_torch():
    torch=types.ModuleType('torch');dist=types.ModuleType('torch.distributed')
    torch.distributed=dist;torch.float64='float64';torch.float32='float32'
    torch.tensor=lambda values,**kwargs:Tensor([core._f32(v) for v in values] if isinstance(values,list) else values)
    torch.zeros=lambda n,**kwargs:Tensor([0.]*n)
    torch.stack=lambda values:Tensor([v.value for v in values])
    torch.maximum=lambda a,b:Tensor(max(a.value,b.value))
    torch.isfinite=lambda a:a._op(0,lambda v,b:math.isfinite(v))
    torch.exp=lambda a:a._op(0,lambda v,b:core._f32(math.exp(v)))
    torch.no_grad=contextlib.nullcontext;torch.optim=types.SimpleNamespace(AdamW=AdamW)
    return torch,dist


class CoreTests(unittest.TestCase):
    def test_protocol_and_identity_before_framework(self):
        with patch.object(core,'_private',side_effect=AssertionError('framework seam touched')):
            with self.assertRaisesRegex(ValueError,'protocol'):core.native(protocol='old')
            with self.assertRaises(TypeError):core.native()
            with self.assertRaisesRegex(ValueError,'identity'):core.save_resume(None,None,None,identity={},cycle_id='unit',steps=0,protocol=core.PROTOCOL)
            with self.assertRaisesRegex(ValueError,'legacy'):core.validate_group({'kind':'legacy','optimization_protocol':core.PROTOCOL},identity={'optimization_protocol':core.PROTOCOL},protocol=core.PROTOCOL)
        self.assertNotIn('torch',sys.modules)

    def test_action_source_and_shape_negative_cases(self):
        core._validate_rollouts(rows())
        for q in (.1,float('nan'),float('inf')):
            bad=rows();bad[0]=types.SimpleNamespace(reward=0.,reward_source='grader:CPU_UNIT_ONLY',segments=[objective.Segment((0,1),(False,True),(None,q))])
            with self.assertRaisesRegex(ValueError,'q'):core._validate_rollouts(bad)
        bad=rows();bad[0]=types.SimpleNamespace(reward=0.,reward_source='grader:CPU_UNIT_ONLY',segments=[])
        with self.assertRaisesRegex(ValueError,'nonempty'):core._validate_rollouts(bad)
        raw={'kind':core.GROUP_KIND,'optimization_protocol':core.PROTOCOL,'rollouts':[{'segments':[{'input_ids':[0,1],'action_mask':[False,True],'old_logprobs':[None]}]}]}
        with patch.object(core,'_private',side_effect=AssertionError('framework seam touched')),self.assertRaisesRegex(ValueError,'lengths'):
            core.validate_group(raw,identity={'optimization_protocol':core.PROTOCOL},protocol=core.PROTOCOL)

    def test_signed_actual_clipping_and_saturation(self):
        rollout=rows(actions=3)[0]
        for advantage,expected in [(1.,1),(-1.,1),(0.,0)]:
            row=diagnostic(rollout,advantage)
            self.assertEqual(row['clipped_surrogate_actions'],expected)
            self.assertEqual(row['active_gradient_contribution_actions'],2 if advantage else 0)
            self.assertEqual(row['compaction_action_count'],6);self.assertEqual(row['interval_count'],6)
            self.assertEqual(row['below_point8'],1);self.assertEqual(row['above_1point2'],1)
        args=([ -2.]*3,[-2.]*3,[0.]*3,[1.]*3)
        for changed in [([-2.]*2,*args[1:]),(args[0],[-2.1]*3,*args[2:]),(*args[:2],[20.,0.,0.],args[3]),(*args[:2],[-20.,0.,0.],args[3]),([.1,-2.,-2.],*args[1:])]:
            with self.assertRaises(ValueError):core._segment_diagnostic(*changed,rollout=rollout,segment=rollout.segments[0],advantage=1.,denominator=3,intervals=6)

    def test_exact_original_source_restore(self):
        original=ast.parse(core.ORIGINAL.read_text());gate=next(n for n in ast.walk(original) if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call) and any(isinstance(a,ast.Constant) and a.value=='All-action independently recomputed native/behavior audit failed' for a in n.value.args))
        identities={core.GROUP_KIND:'e2b_native_fresh_K6_group_v5',core.CYCLE_KIND:'e2b_grpo_full_cycle_v5',core.RESUME_FORMAT:'e2b_grpo_native_resume_v5',core.ADAPTER_KIND:'e2b_native_actor_adapter_v5'}
        class Undo(ast.NodeTransformer):
            def visit_Constant(self,node):
                if isinstance(node.value,str) and node.value in identities:node.value=identities[node.value]
                return node
            def visit_Dict(self,node):
                kept=[i for i,k in enumerate(node.keys) if not (isinstance(k,ast.Constant) and k.value=='optimization_protocol')]
                node.keys=[node.keys[i] for i in kept];node.values=[node.values[i] for i in kept]
                return self.generic_visit(node)
            def visit_Assign(self,node):
                if any(isinstance(t,ast.Name) and t.id in ('_offpolicy_rows','_offpolicy_loss_rows') for t in node.targets):return None
                if isinstance(node.value,ast.Call) and isinstance(node.value.func,ast.Name) and node.value.func.id=='_offpolicy_loss':
                    self_outer.assertEqual(ast.unparse(ast.Tuple(node.value.args[:4],ast.Load())),'(helper, rollout, real, _offpolicy_loss_rows)')
                    node.value.func=ast.Attribute(ast.Name('helper',ast.Load()),'segment_loss',ast.Load());node.value.args=node.value.args[4:]
                return self.generic_visit(node)
            def visit_Expr(self,node):
                if isinstance(node.value,ast.Call) and isinstance(node.value.func,ast.Name):
                    if node.value.func.id=='_offpolicy_finish':return copy.deepcopy(gate)
                    if node.value.func.id in ('_offpolicy_observe','_offpolicy_finish_loss'):return None
                return self.generic_visit(node)
        self_outer=self
        restored=Undo().visit(core.original_tree())
        self.assertEqual(ast.dump(restored,include_attributes=False),ast.dump(original,include_attributes=False))
        self.assertEqual(core.sha(core.ORIGINAL),core.ORIGINAL_SHA)
        self.assertIn('All-action independently recomputed native/behavior audit failed',core.ORIGINAL.read_text())

    def test_actual_original_formula_derivatives(self):
        node=next(n for n in ast.parse(OBJECTIVE.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='clipped_grpo_loss')
        scope={'Any':object};exec(compile(ast.Module([node],type_ignores=[]),str(OBJECTIVE),'exec'),scope)
        with patch.dict(sys.modules,{'torch':dual_torch()}):
            for advantage in (2.,-2.,0.):
                for ratio in (.7,1.,1.3):
                    value=scope['clipped_grpo_loss'](Dual(-2.+math.log(ratio),1.),Dual(-2.),advantage,clip_epsilon=.2)/12
                    clipped=(advantage>0 and ratio>1.2) or (advantage<0 and ratio<.8)
                    expected=0. if clipped or not advantage else -ratio*advantage/12
                    self.assertAlmostEqual(value.derivative,expected,places=12)
                    self.assertAlmostEqual(value.value,-min(ratio*advantage,min(max(ratio,.8),1.2)*advantage)/12,places=12)

    def test_original_objective_dispatch_restored_even_on_failure(self):
        scope={};exec(compile('def clipped_grpo_loss(current, old, advantage, *, clip_epsilon):\n return (current,old,advantage,clip_epsilon)\n',str(OBJECTIVE),'exec'),scope)
        original=scope['clipped_grpo_loss'];helper=types.SimpleNamespace(objective=types.SimpleNamespace(clipped_grpo_loss=original))
        rollout=rows()[0];segment=rollout.segments[0];calls=[]
        helper.segment_loss=lambda policy,segment,advantage,**kwargs:helper.objective.clipped_grpo_loss('actual-p','actual-q',advantage,clip_epsilon=.2)
        with patch.object(core,'_observe',side_effect=lambda *args:calls.append(args)):
            result=core._loss(helper,rollout,True,[],None,segment,1.,compaction_action_count=2,compaction_count=6)
        self.assertEqual(result,('actual-p','actual-q',1.,.2));self.assertEqual(len(calls),1)
        self.assertIs(helper.objective.clipped_grpo_loss,original)
        with patch.object(core,'_observe',side_effect=ValueError('bad actual q')),self.assertRaisesRegex(ValueError,'bad actual q'):
            core._loss(helper,rollout,True,[],None,segment,1.,compaction_action_count=2,compaction_count=6)
        self.assertIs(helper.objective.clipped_grpo_loss,original)
        helper.segment_loss=lambda *args,**kwargs:helper.objective.clipped_grpo_loss('p','q',1.,clip_epsilon=.1)
        with self.assertRaisesRegex(ValueError,'dispatch'):core._loss(helper,rollout,True,[],None,segment,1.,compaction_action_count=2,compaction_count=6)
        self.assertIs(helper.objective.clipped_grpo_loss,original)

    def test_original_zero_variance_executes_zero_step_and_retains_failed_audit(self):
        rollouts=rows(reward=lambda i:0.);private=core._private();torch,dist=audit_torch()
        helper=types.SimpleNamespace(objective=objective,require_arithmetic_context=lambda:None,
            score_selected_actions=lambda view,segment:Tensor([-1.9]*segment.action_count),
            segment_loss=lambda *args,**kwargs:(_ for _ in ()).throw(AssertionError('backward loss in zero-variance group')))
        optimizer=AdamW();policy=Policy()
        with patch.object(private,'native',return_value=helper),patch.dict(sys.modules,{'torch':torch,'torch.distributed':dist}):
            result=core.train_one_group(policy,rollouts,optimizer,prepared_sha256='a'*64,protocol=core.PROTOCOL)
            with self.assertRaisesRegex(ValueError,'reused'):core.train_one_group(policy,rollouts,optimizer,prepared_sha256='a'*64,protocol=core.PROTOCOL)
        self.assertEqual(result['optimizer_steps'],0);self.assertTrue(result['zero_variance_group'])
        self.assertEqual(optimizer.steps,0);self.assertFalse(optimizer.state);self.assertTrue(policy.training)
        self.assertEqual(result['audit']['original_correspondence_status'],'failed')
        self.assertFalse(result['audit']['original_behavior_replaced'])
        self.assertEqual(result['audit']['actual_loss_diagnostics']['status'],'zero_variance_skip_no_backward')
        self.assertEqual(result['audit']['action_tokens'],6)

    def test_all_clipped_informative_and_coverage_fail(self):
        rollouts=rows(actions=3);advantages=objective.rollout_advantages(rollouts)
        reports=[diagnostic(r,advantages[(r.task_id,r.rollout_id)],(1.4,)*3 if r.reward else (.5,)*3) for r in rollouts]
        audit={'action_tokens':18,'mean_abs_logprob_error':.2,'max_abs_logprob_error':.3}
        with self.assertRaisesRegex(ValueError,'all surrogate'):core._finish_audit(audit,rollouts,reports,advantages,None,1,'a'*64)
        with self.assertRaisesRegex(ValueError,'all contributions'):core._finish_loss({},rollouts,reports,None,1)
        with self.assertRaisesRegex(ValueError,'coverage'):core._coverage(rollouts,reports[:-1],None,1)
        with self.assertRaisesRegex(ValueError,'coverage'):core._coverage(rollouts,reports+[reports[0]],None,1)


if __name__=='__main__':
    started=time.monotonic();result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(CoreTests))
    required=lambda value,message:None if value else (_ for _ in ()).throw(AssertionError(message))
    required('torch' not in sys.modules,'Real Torch import forbidden')
    proof={'status':'PASS' if result.wasSuccessful() else 'FAIL','tests_run':result.testsRun,
        'failures':len(result.failures),'errors':len(result.errors),'seconds':time.monotonic()-started,
        'max_RSS_MiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
        'CPU_affinity':sorted(__import__('os').sched_getaffinity(0)),
        'framework_imported':False,'GPU_jobs_launched':0,'synthetic_unit_fixtures_only':True,
        'scope':'Protocol/source seam and analytic objective/lifecycle checks only; no actual GRPO/quality/speed admission.',
        'original_SHA256':core.sha(core.ORIGINAL),'core_SHA256':core.sha(CORE),
        'test_SHA256':core.sha(Path(__file__)),'objective_SHA256':core.sha(OBJECTIVE),
        'proposal_SHA256':core.sha(HERE/'e2b-offpolicy-baseline-decision-v1.json'),
        'protocol':core.PROTOCOL,'group_kind':core.GROUP_KIND,'resume_format':core.RESUME_FORMAT,
        'adapter_kind':core.ADAPTER_KIND,'cycle_kind':core.CYCLE_KIND,
        'original_correspondence_audit':{'mean_limit':.02,'max_limit':.10,'retained_raw_result':True,'original_core_gate_unchanged':True},
        'actual_loss_guard':'Actual training-mode original objective inputs checked without another forward; original formula pointer restored in finally.',
        'training_quality':'unmeasured'}
    output=HERE/'e2b-offpolicy-cycle-core-v1-cpu-proof-v2.json'
    with output.open('x') as stream:json.dump(proof,stream,indent=2);stream.write('\n')
    print(json.dumps(proof));sys.exit(0 if result.wasSuccessful() else 1)
