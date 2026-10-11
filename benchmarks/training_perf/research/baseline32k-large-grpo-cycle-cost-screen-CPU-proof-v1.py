"""CPU scalar/source routing proof; no model-gradient or runtime qualification."""
import ast
from dataclasses import dataclass
import hashlib
import importlib.util
import inspect
import json
import math
from pathlib import Path
import resource
import subprocess
import sys
import time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def original_function(path, name, namespace, *, remove_torch_import=False):
    node = next(n for n in ast.parse(path.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == name)
    if remove_torch_import:
        assert isinstance(node.body[0], ast.Import) and node.body[0].names[0].name == 'torch'
        node.body.pop(0)  # Only a scalar stub replaces the local framework import.
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path) + ':CPU_scalar_stub', 'exec'), namespace)
    return namespace[name]


@dataclass
class Segment:
    input_ids: tuple
    action_mask: tuple
    old_logprobs: tuple
    resum_segment_index: int = 0

    @property
    def action_count(self): return sum(self.action_mask)


class Scalars:
    def __init__(self, values): self.values = list(values)
    def float(self): return self
    def clamp(self, low, high): return Scalars(min(high, max(low, x)) for x in self.values)
    def __sub__(self, other): return Scalars(a-b for a,b in zip(self.values, other.values))
    def __mul__(self, scalar): return Scalars(x*scalar for x in self.values)
    def sum(self): return sum(self.values)


def fixture(rewards):
    rollouts = []
    for rank, reward in enumerate(rewards):
        segments = []
        for index in range(rank + 1):
            prompt, actions = 3 + rank + index, 1 + ((rank + 2*index) % 4)
            segments.append(Segment(tuple(range(prompt+actions)), (False,)*prompt + (True,)*actions,
                (None,)*prompt + (-1.,)*actions, index//2))
        rollouts.append(SimpleNamespace(task_id='requests_7505', rollout_id=str(rank), reward=reward,
            segments=segments, action_count=sum(s.action_count for s in segments)))
    return rollouts


def main():
    resource.setrlimit(resource.RLIMIT_AS, (512*2**20, 512*2**20))
    began = time.monotonic()
    worker_path = HERE / 'baseline32k-large-grpo-cycle-cost-screen-worker-v1.py'
    controller_path = HERE / 'baseline32k-large-grpo-cycle-cost-screen-controller-v1.py'
    spec = importlib.util.spec_from_file_location('held_cost_worker', worker_path)
    worker = importlib.util.module_from_spec(spec); spec.loader.exec_module(worker)
    assert not any(n.split('.')[0] in ('torch','transformers','numpy','pynvml') for n in sys.modules)
    for helper in (worker.admission, worker.rank_leases, worker.queue_sources):
        assert helper.__globals__ is worker.capacity_namespace
        assert helper.__globals__['ENTRY'] == worker_path
        assert helper.__globals__['PREP'] == worker.PREP and helper.__globals__['AP'] == worker.AP
        assert helper.__globals__['validate_plan'] is worker.validate_plan
    assert worker.run.__globals__['screen'] is worker.screen
    assert worker.run.__globals__['rank_leases'] is worker.rank_leases
    assert worker.run.__globals__['AP'] == worker.AP
    worker.run_source()  # Includes whole original worker inverse outside the declared seams.
    paths = dict(schedule=ROOT/'grpo_workstation_lab/adapters/qat_serial_segment_schedule_v1.py',
        training=ROOT/'benchmarks/resum_training.py', objective=ROOT/'grpo_workstation_lab/adapters/resum_grpo_training_v1.py')
    ns = dict(Segment=Segment, Rollout=SimpleNamespace, Any=object, math=math)
    serial = original_function(paths['schedule'], 'serialized_segment_schedule', ns)
    advantages = original_function(paths['training'], 'rollout_advantages', ns)
    denominators = original_function(paths['training'], 'compaction_denominators', ns)
    stub = SimpleNamespace(exp=lambda x: Scalars(math.exp(v) for v in x.values),
        minimum=lambda a,b: Scalars(min(x,y) for x,y in zip(a.values,b.values)))
    ns['torch'] = stub
    clipped = original_function(paths['training'], 'clipped_grpo_loss', ns, remove_torch_import=True)
    paper_calls = []
    def segment_loss(policy, segment, advantage, *, compaction_action_count, compaction_count,
                     chunk_size, clip_epsilon, device):
        assert chunk_size == 128 and clip_epsilon == .2
        paper_calls.append((compaction_action_count,compaction_count))
        old = [q for q in segment.old_logprobs if q is not None]
        # Scalar-only retained actual-q equation, including both clip sides and exp clamp.
        delta = [-.5, -.1, .1, .5]
        new = [q + delta[i % 4] for i,q in enumerate(old)]
        return clipped(Scalars(new), Scalars(old), advantage, clip_epsilon=.2)/(compaction_action_count*compaction_count)
    ns['old'] = SimpleNamespace(resum=SimpleNamespace(segment_loss=segment_loss))
    paper = original_function(paths['objective'], 'paper_segment_loss', ns)
    checks = []
    for rewards in ([1.,0.,0.,0.,0.,0.], [1.,0.,0.,0.,0.,1.]):
        rollouts = fixture(rewards); adv = advantages(rollouts); den, intervals = denominators(rollouts)
        ns['_GROUP'] = dict(denominators=den, interval_count=intervals,
            calls=sum(len(r.segments) for r in rollouts), actions=sum(r.action_count for r in rollouts))
        def scheduled(rollouts, adv, *, rank, world_size):
            rows = serial(rollouts, adv, rank=rank, world_size=world_size)
            value = worker.original.load(HERE/'baseline32k-large-grpo-cycle-resident-v2.py', 'CPU_observer').ObservedSchedule(rows, [{} for _ in rows])
            return value
        ns['serialized_segment_schedule'] = scheduled
        selected = [worker.canonical_first(ns, rollouts, adv, rank)[0] for rank in range(6)]
        assert sum(row[3] for row in selected) == 1 and selected[0][1] is rollouts[0].segments[0]
        local = [6*paper(None,r,s,a,None) for r,s,a,_ in selected]
        assert math.isclose(sum(local)/6, paper(None,*selected[0][:3],None), rel_tol=1e-15)
        assert all(x == 0 for x in local[1:])
        checks.append(dict(rewards=rewards, complete_K6_advantages=list(adv.values()),
            complete_calls=ns['_GROUP']['calls'], complete_actions=ns['_GROUP']['actions'],
            compaction_intervals=intervals, first_interval_action_count=den[('requests_7505','0',0)],
            canonical_segment_preserved=True, native_padding_preserved=True,
            partial_scalar_sum6_then_AVG_equals_original_first_loss=True))
    for advantage in (-2., 0., 2.):
        qs = [-2., -4., -8., -.5]; diffs = [-.5,-.1,.1,.5]
        got = clipped(Scalars(q+d for q,d in zip(qs,diffs)), Scalars(qs), advantage, clip_epsilon=.2)
        expected = -sum(min(math.exp(d)*advantage, min(1.2,max(.8,math.exp(d)))*advantage) for d in diffs)
        assert math.isclose(got,expected,rel_tol=1e-15,abs_tol=1e-15)
    import copy
    prep = dict(default_off=True, dispatch_allowed=False, timeout_seconds=900, operation=worker.operation(),
        actual_closed_K6_inputs_present=True, actual_original_six_seeds=[2026092900+i for i in range(6)],
        original_update=dict(maximum_segment_tokens=32768,policy_version='base',resume=None,
            learning_rate=1e-5,backward_only=True,preflight=False),
        cost=dict(worker_seconds=830,controller_seconds=880,queue_seconds=900,cpu_threads=26,
            host_max_ram_gib=160,total_with_observers_max_ram_gib=168,
            allocator_bytes={str(i):22*2**30 for i in range(6)}))
    plan = copy.deepcopy(prep)
    plan.update(default_off=False,dispatch_allowed=True,root_admission=dict(
        review={'CPU_stub_only':True},attempt_id='0'*32,admitted=True))
    assert worker.validate_plan(prep,plan) is plan
    mutations = 0
    for section in ('operation','original_update','cost'):
        for key,value in prep[section].items():
            bad = copy.deepcopy(plan); bad[section][key] = 'CPU_mutation' if value is None else None
            try: worker.validate_plan(prep,bad)
            except ValueError: mutations += 1
            else: raise AssertionError('Unprotected '+section+'.'+key)
    for path in (worker_path,controller_path):
        result = subprocess.run([sys.executable,str(path)],capture_output=True,text=True,timeout=3,
            env={**__import__('os').environ,'CUDA_VISIBLE_DEVICES':''})
        assert result.returncode == 0 and json.loads(result.stdout)['default_off'] is True
        help_result = subprocess.run([sys.executable,str(path),'--help'],capture_output=True,text=True,timeout=3)
        assert help_result.returncode == 0
    source = inspect.getsource(worker.screen)
    assert '.step(' not in source and 'AdamW(' not in source
    assert "loss * dist.get_world_size()).backward()" in source
    assert 'runtime_factory.gradient_mean_allreduce(policy)' in source
    assert 'namespace[\'paper_segment_loss\'](policy, rollout, segment, advantage, device)' in source
    assert 'original_all_action_audit_passed=None' in source
    assert not any(n.split('.')[0] in ('torch','transformers','numpy','pynvml') for n in sys.modules)
    value = dict(schema='original_first_segment_cost_screen_CPU_proof_v1',passed=True,
        seconds=time.monotonic()-began,CPU_core=45,RAM_limit_bytes=512*2**20,
        helper_namespace_and_AP_routing=True,original_native_worker_inverse=True,
        original_complete_K6_validation_and_preparation_functions_retained=True,
        original_all_action_audit_function_and_full_density_gates_unchanged=True,
        original_population_advantages_and_compaction_normalizers=True,checks=checks,
        exact_original_clipped_surrogate_scalar_equation=True,
        local_torch_import_replaced_by_scalar_stub_only=True,model_gradient_qualification=False,
        original_source_functions_compiled=['serialized_segment_schedule','rollout_advantages',
            'compaction_denominators','paper_segment_loss','clipped_grpo_loss'],
        protected_operation_update_cost_mutations_rejected=mutations,
        default_off_and_help_subprocesses_passed=True,
        CPU_proof_draft_failure='Initial mutation test replaced expected resume=None with None; corrected to a different sentinel before qualification.',
        GPU_framework_Docker_calls=0,
        authority_minted=False,optimizer_steps=0,complete_cycles=0,numerical_qualified=False,
        source_sha256={str(path):hashlib.sha256(path.read_bytes()).hexdigest()
            for path in [Path(__file__).resolve(),worker_path,controller_path,*paths.values()]})
    output = Path(__file__).with_suffix('.json')
    with output.open('x') as stream: json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps(dict(passed=True,output=str(output),seconds=value['seconds'],mutations_rejected=mutations)))


if __name__ == '__main__': main()
