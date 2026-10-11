"""Native first parallel wave: six original real calls, no optimizer."""
import ast, inspect
from datetime import datetime, timezone
from pathlib import Path
from types import FunctionType, SimpleNamespace

prior = __import__('baseline32k-large-grpo-cycle-cost-screen-worker-v4')
HERE, ROOT = prior.HERE, prior.ROOT
ENTRY = Path(__file__).resolve()
PREP = HERE / 'baseline32k-large-grpo-cycle-cost-screen-PREP-v5.json'
AP = HERE / 'baseline32k-large-grpo-cycle-cost-screen-admitted-v5.json'


def operation():
    value = prior.operation()
    value.update(recipe='large_grpo_original_first_parallel_wave_cost_screen',
        selector='actual_original_parallel_wave_0', real_owner_rank=None,
        real_owner_ranks=list(range(6)), native_T2_padding_ranks=[], real_call_count=6,
        original_schedule='native_v11_parallel_inherited_by_v25',
        original_round_count_for_actual_K6=22)
    return value


validate_plan = FunctionType(prior.validate_plan.__code__, dict(prior.validate_plan.__globals__, operation=operation), prior.validate_plan.__name__)
capacity_namespace = dict(prior.capacity_namespace, ENTRY=ENTRY, PREP=PREP, AP=AP, validate_plan=validate_plan)
for name, value in prior.capacity_namespace.items():
    if isinstance(value, FunctionType) and value.__globals__ is prior.capacity_namespace:
        function = FunctionType(value.__code__, capacity_namespace, value.__name__, value.__defaults__, value.__closure__)
        function.__kwdefaults__ = value.__kwdefaults__; capacity_namespace[name] = function
capacity_namespace['validate_plan'] = validate_plan
capacity = SimpleNamespace(**capacity_namespace)
admission, queue_sources, rank_leases = capacity.admission, capacity.queue_sources, capacity.rank_leases
require, read, sha = capacity.require, capacity.read, capacity.sha


def load(path, name):
    path = Path(path)
    if path == HERE / 'baseline32k-large-grpo-cycle-resident-v2.py':
        path = HERE / 'baseline32k-large-grpo-cycle-resident-v3.py'
    return prior.load(path, name)


def write(path, value):
    if Path(path).name.endswith(('.screen.json','.result.json')):
        value = dict(value, scope='Actual original first parallel wave of six real calls; complete K6 normalization, no Adam/full-group/cycle/MFU qualification.',
            actual_diagnostic_real_calls=6, actual_native_parallel_wave=0,
            original_complete_K6_calls=128, original_complete_K6_actions=93395)
    capacity.write(path, value)


def canonical_first(namespace, rollouts, advantages, rank):
    schedule = namespace['serialized_segment_schedule'](rollouts, advantages, rank=rank, world_size=6)
    require(namespace['_GROUP']['calls'] == 128 and namespace['_GROUP']['actions'] == 93395
        and len(schedule) == 22, 'Actual complete K6 and native22 parallel waves')
    flat = [(rollout,segment) for rollout in rollouts for segment in rollout.segments]
    row = list.__getitem__(schedule,0)
    rollout,segment = flat[rank]
    require(row[0] is rollout and row[1] is segment and row[3] is True
        and row[2] == advantages[(rollout.task_id,rollout.rollout_id)], 'Unchanged actual rank-specific first native parallel-wave tuple')
    description = dict(schedule.descriptions[0])
    require(description['original_flat_segment_index'] == rank and description['real_segment'] is True,
        'Truthful first parallel-wave observer metadata')
    return row, description


def parity_receipt(path, evidence, passed, namespace):
    write(path, dict(evidence, mean_limit=.02, max_limit=.10,
        local_selected_call_parity_passed=passed, collective_qualification_unknown=True,
        observed_UTC=datetime.now(timezone.utc).isoformat(),
        observed_monotonic=namespace['time'].monotonic(), optimizer_steps=0,
        full_group_qualified=False, scope='Rank-local evidence before unchanged collective parity gate'))


original_screen = prior.namespace['screen']
original_parity = original_screen.__globals__['scoped_parity']
parity_source = inspect.getsource(original_parity)
screen_source = inspect.getsource(original_screen)
signature = 'def scoped_parity(namespace, policy, segment, real, device, execution):'
new_signature = signature.replace('execution):', 'execution, evidence_output):')
gate = '            decision = torch.tensor(int(passed), dtype=torch.int32, device=device)'
receipt = '            parity_receipt(evidence_output, evidence, passed, namespace)\n'
call = '            parity = scoped_parity(namespace, policy, segment, real, device, runtime_factory.execution)'
new_call = call[:-1] + ", evidence_output=output / f'rank{rank}.parity.json')"
assert parity_source.count(signature) == parity_source.count(gate) == screen_source.count(call) == 1
routed_parity = parity_source.replace(signature,new_signature).replace(gate,receipt+gate)
routed_screen = screen_source.replace(call,new_call)
assert routed_parity.replace(new_signature,signature).replace(receipt,'') == parity_source
assert routed_screen.replace(new_call,call) == screen_source
screen_globals = dict(original_screen.__globals__, canonical_first=canonical_first,
    require=require, read=read, sha=sha, write=write, parity_receipt=parity_receipt)
exec(compile(ast.parse(routed_parity+routed_screen),str(ENTRY)+':retained_parity_receipt','exec'),screen_globals)
scoped_parity, screen = screen_globals['scoped_parity'], screen_globals['screen']
namespace = dict(prior.namespace, ENTRY=ENTRY, PREP=PREP, AP=AP, capacity=capacity,
    admission=admission, queue_sources=queue_sources, rank_leases=rank_leases,
    require=require, read=read, write=write, sha=sha, load=load, screen=screen)
run = FunctionType(prior.run.__code__, namespace, prior.run.__name__)
main = FunctionType(prior.main.__code__, dict(prior.main.__globals__, run=run, admission=admission, require=require), prior.main.__name__)

if __name__ == '__main__':main()
