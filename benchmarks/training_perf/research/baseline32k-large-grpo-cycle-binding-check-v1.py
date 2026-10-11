"""CPU checks of private original-learner bindings; no arithmetic qualification."""
import ast
from contextlib import contextmanager
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
from types import ModuleType, SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    assert os.sched_getaffinity(0) == {45} and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    candidate = load(HERE / 'baseline32k-large-grpo-cycle-learner-v2.py')
    events = []
    resum = ModuleType('CPU_original_resum_facade')
    resum.selected_logprobs = lambda: 'original'
    def reload(policy, adapter_dir, *, rank):
        policy.forward('before')
        policy.forward('after')
        return True
    resum.verify_adapter_reload = reload
    def segment_loss(policy, segment, advantage, **kwargs):
        events.append(('objective', advantage, kwargs))
        return loss
    resum.segment_loss = segment_loss
    resum._train_collective_finite_loss = lambda value, device: events.append(('finite', device))
    old = ModuleType('CPU_old')
    old.resum = resum
    old.assert_frozen_base = lambda policy: events.append('frozen')
    original = ModuleType('resum_grpo_training_v1')
    contract = dict(rank=32, alpha=64, clip_epsilon=.2, kl_coefficient=0., zero_variance_optimizer_steps=0)
    original.CONTRACT, original._BASE_CONTRACT, original.old = contract, dict(contract), old
    original.dist = SimpleNamespace(get_world_size=lambda: 6,
        destroy_process_group=lambda *args: events.append(('destroy', args)))
    original._GROUP = {'denominators': {('requests_7505', 'rollout0', 0): 123}, 'interval_count': 7}
    original_source = (ROOT / 'grpo_workstation_lab/adapters/resum_grpo_training_v1.py').read_text()
    tree = ast.parse(original_source)
    retained = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                and node.name in ('paper_segment_loss', 'update')]
    exec(compile(ast.Module(body=retained, type_ignores=[]), '<actual-original-functions>', 'exec'), vars(original))
    exec('def _parent_admission(args):\n a="resum_grpo_training_admissions_v1"; b="resum_grpo_training_v1_source_review"; return a,b\n'
         'def audit_rollout_parity(policy, schedule, device):\n policy.forward("audit"); return old.resum.selected_logprobs()\n', vars(original))
    head = SimpleNamespace(__name__='qat_bf16_softcap_logprobs_v1', selected_logprobs=lambda: 'native-head')
    class Policy:
        def forward(self, value):
            events.append(('forward', value))
            return value
    policy = Policy()
    def guard(target):
        assert target is policy
        events.append('guard')
    @contextmanager
    def scope(target):
        assert target is policy
        events.append('enter')
        yield
        events.append('exit')
    class Loss:
        def detach(self): return self
        def item(self): return .75
        def __mul__(self, scale):
            events.append(('world_scale', scale))
            return self
        def backward(self): events.append('backward')
    loss = Loss()
    factory = SimpleNamespace(make_policy=lambda base: policy, init_policy=lambda *args: (policy, None),
                              close=lambda: events.append('close'))
    prepared = candidate.bind(original, head, factory, scope, guard, lambda target: {},
        lambda target: events.append('GPU_AVG'), enabled=True)
    ns = prepared.update.__globals__
    assert ns['old'] is not old and ns['old'].resum is not resum and ns['dist'] is not original.dist
    assert resum.selected_logprobs() == 'original' and ns['old'].resum.selected_logprobs() == 'native-head'
    rollout = SimpleNamespace(task_id='requests_7505', rollout_id='rollout0')
    segment = SimpleNamespace(input_ids=[1, 2], resum_segment_index=0)
    ns['_GROUP'] = original._GROUP
    assert prepared.backward_segment(policy, rollout, segment, .5, 'CPU_contract') == .75
    objective = next(event for event in events if isinstance(event, tuple) and event[0] == 'objective')
    assert objective == ('objective', .5, dict(compaction_action_count=123, compaction_count=7,
                                             chunk_size=128, clip_epsilon=.2, device='CPU_contract'))
    assert events.index('enter') < events.index('backward') < events.index('exit')
    assert ('world_scale', 6) in events
    ns['old'].assert_frozen_base(policy)
    ns['old'].assert_frozen_base(policy)
    assert events.count('GPU_AVG') == 1
    assert prepared.audit_rollout_parity(policy, [], 'CPU_contract') == 'native-head'
    assert ns['old'].resum.verify_adapter_reload(policy, Path('unused'), rank=0)
    assert 'forward' not in policy.__dict__ and events.count('enter') == events.count('exit') == 4
    ns['dist'].destroy_process_group()
    assert events[-2:] == ['close', ('destroy', ())]
    assert prepared._parent_admission(None) == ('grpo_fullcycle_large_native_resident_default_v1_admissions',
                                               'grpo_fullcycle_large_native_resident_default_v1_source_review')
    # Execute the exact compiled norm block with represented scalar stubs on
    # six replicated ranks. This checks contributor/callback semantics only.
    private_tree, proof = candidate.update_source()
    function = private_tree.body[0]
    begin = next(i for i, n in enumerate(function.body) if isinstance(n, ast.Try))
    body = function.body[begin].body
    start = next(i for i, n in enumerate(body) if isinstance(n, ast.Assign)
                 and any(isinstance(t, ast.Name) and t.id == 'local_sq' for t in n.targets))
    end = next(i for i, n in enumerate(body[start:], start) if isinstance(n, ast.Assign)
               and any(isinstance(t, ast.Name) and t.id == 'output' for t in n.targets))
    block = compile(ast.Module(body=body[start:end], type_ignores=[]), '<exact-private-norm>', 'exec')
    class Scalar:
        def __init__(self, value): self.value = value
        def __iadd__(self, value): self.value += value.value; return self
        def __imul__(self, value): self.value *= value; return self
        def float(self): return self
        def square(self): return Scalar(self.value**2)
        def sum(self): return self
        def sqrt(self): return Scalar(math.sqrt(self.value))
        def all(self): return bool(self.value)
        def item(self): return self.value
    torch = SimpleNamespace(float32='FP32', zeros=lambda *a, **k: Scalar(0),
        tensor=lambda value, **k: Scalar(value), isfinite=lambda gradient: Scalar(math.isfinite(gradient.value)))
    norms = []
    for rank in range(6):
        dist = SimpleNamespace(ReduceOp=SimpleNamespace(MIN='MIN'), all_reduce=lambda value, op: None,
            broadcast=lambda value, src: setattr(value, 'value', 5.))
        namespace = dict(torch=torch, dist=dist, rank=rank, gradients=[Scalar(3), Scalar(4)], device='stub', math=math)
        exec(block, namespace)
        norms.append(namespace['norm'])
    assert norms == [5.] * 6
    report = dict(status='CPU_PRIVATE_BINDING_CONTRACT_CHECKS_PASS', GPU_Docker_framework_calls=0,
        real_original_objective_function_and_update_wrapper_loaded=True,
        shared_original_module_unchanged=True, original_interval_and_action_normalization_retained=True,
        complete_scope_encloses_backward_and_audit_and_each_reload_forward=True,
        gradient_GPU_AVG_requested_once_after_accumulation=True,
        norm_replicated_contributor_count=1, stub_six_rank_norms=norms,
        raw_cleanup_precedes_default_NCCL_shutdown=True, source_inverse_proof=proof,
        source_sha256={str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in (
            Path(__file__).resolve(), HERE / 'baseline32k-large-grpo-cycle-learner-v2.py',
            HERE / 'grpo-fullcycle-large-default-20261011-learner-v1.py')},
        numerical_qualified=False, pilot_training_quality_qualified=False,
        scope='CPU API/global/callback and original source contracts only. Scalar stubs do not establish GPU arithmetic, memory fit, all-action parity, Adam correctness or complete-cycle performance.')
    path = HERE / 'baseline32k-large-grpo-cycle-binding-check-v1.json'
    with path.open('x') as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
        stream.write('\n')
    print(json.dumps(dict(status=report['status'], evidence=str(path), GPU_Docker_framework_calls=0)))


if __name__ == '__main__':
    main()
