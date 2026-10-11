"""Held hypothesis: preserve real-owner/order, parallelize six serial segments.

Only CPU schedule/weight evidence is produced. This is not a model-gradient,
performance, numerical, quality, lease or GPU-dispatch qualification.
"""
import ast
from collections import Counter
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import resource
import sys
import time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def parallel_segment_schedule(rollouts, advantages, *, rank, world_size, original_serialized):
    serial = original_serialized(rollouts, advantages, rank=rank, world_size=world_size)
    real = [row for row in serial if row[3]]
    waves = (len(serial) + world_size - 1) // world_size
    if len(real) < waves:
        real.append(next(row for row in serial if not row[3]))
    return real


def original_function(path, name, namespace):
    node = next(n for n in ast.parse(path.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path) + ':CPU_stub_binding', 'exec'), namespace)
    return namespace[name]


class StubSegment:
    def __init__(self, input_ids, action_mask, old_logprobs, resum_segment_index=0):
        self.input_ids, self.action_mask, self.old_logprobs = input_ids, action_mask, old_logprobs
        self.resum_segment_index = resum_segment_index

    @property
    def action_count(self):
        return sum(self.action_mask)


def fixture(call_counts, rewards):
    result = []
    for rank, (calls, reward) in enumerate(zip(call_counts, rewards)):
        segments = []
        for index in range(calls):
            prompt, actions = 3 + rank*7 + index*3, 1 + (rank + 2*index) % 7
            segments.append(StubSegment(tuple(range(prompt+actions)), (False,)*prompt + (True,)*actions,
                (None,)*prompt + (0.,)*actions, index//2))
        result.append(SimpleNamespace(task_id='CPU_fixture_only', rollout_id=str(rank), reward=reward,
            segments=segments, action_count=sum(s.action_count for s in segments)))
    return result


def main():
    resource.setrlimit(resource.RLIMIT_AS, (512*2**20, 512*2**20))
    began = time.monotonic()
    paths = dict(schedule=ROOT/'grpo_workstation_lab/adapters/qat_serial_segment_schedule_v1.py',
        training=ROOT/'benchmarks/resum_training.py', objective=ROOT/'grpo_workstation_lab/adapters/resum_grpo_training_v1.py',
        reduction=HERE/'grpo-fullcycle-large-default-20261011-fullmodel-v1.py',
        transport=HERE/'sft31-32k-context-resume-20261011-grouped-owner-transport-v1.py',
        resident=HERE/'baseline32k-large-grpo-cycle-resident-v1.py')
    ns = dict(Segment=StubSegment, Rollout=SimpleNamespace, math=math)
    serial = original_function(paths['schedule'], 'serialized_segment_schedule', ns)
    advantages_fn = original_function(paths['training'], 'rollout_advantages', ns)
    denominators_fn = original_function(paths['training'], 'compaction_denominators', ns)
    calls = []
    def segment_loss(policy, segment, advantage, *, compaction_action_count, compaction_count, chunk_size, clip_epsilon, device):
        assert chunk_size == 128 and clip_epsilon == .2
        calls.append((compaction_action_count, compaction_count, chunk_size, clip_epsilon))
        # Exact symbolic per-action coefficients; no tensor/model/gradient is asserted.
        return Fraction.from_float(advantage)*segment.action_count/(compaction_action_count*compaction_count)
    ns['old'] = SimpleNamespace(resum=SimpleNamespace(segment_loss=segment_loss))
    paper_loss = original_function(paths['objective'], 'paper_segment_loss', ns)
    checks = []
    for counts, rewards in [([1,2,3,4,5,4],[1.,0.,0.,0.,0.,0.]), ([5,1,7,2,3,8],[1.,0.,1.,0.,1.,0.])]:
        rollouts = fixture(counts, rewards)
        advantages = advantages_fn(rollouts)
        denominators, intervals = denominators_fn(rollouts)
        ns['_GROUP'] = dict(denominators=denominators, interval_count=intervals)
        baseline = [serial(rollouts, advantages, rank=r, world_size=6) for r in range(6)]
        candidate = [parallel_segment_schedule(rollouts, advantages, rank=r, world_size=6, original_serialized=serial) for r in range(6)]
        N = sum(counts); waves = (N+5)//6
        assert all(len(rows) == waves for rows in candidate)
        assert all([id(segment) for _,segment,_,real in before if real] == [id(segment) for _,segment,_,real in after if real]
                   for before,after in zip(baseline,candidate))
        def coverage(schedule):
            return Counter((rollout.rollout_id, id(segment), position) for rows in schedule
                for rollout,segment,_,real in rows if real for position,active in enumerate(segment.action_mask) if active)
        assert coverage(baseline) == coverage(candidate)
        assert all(value == 1 for value in coverage(candidate).values())
        def weighted(schedule):
            local = [sum((6*paper_loss(None,rollout,segment,advantage,None) for rollout,segment,advantage,_ in rows), Fraction())
                     for rows in schedule]
            return local, sum(local)/6
        local_old, global_old = weighted(baseline)
        local_new, global_new = weighted(candidate)
        assert local_old == local_new and global_old == global_new
        assert sum(not row[3] for rows in candidate for row in rows) == 6*waves-N
        assert all(row[3] for rows in candidate for row in rows[:-1])
        checks.append(dict(stub_fixture=True, original_calls=N, calls_per_episode=counts,
            actions_per_episode=[r.action_count for r in rollouts], compaction_intervals=intervals,
            serial_collective_rounds=N, parallel_collective_rounds=waves,
            final_wave_padding=6*waves-N, exact_real_action_coverage=True,
            exact_per_rank_scalar_weight_equality=True, exact_sum6_then_AVG_scalar_equality=True,
            real_owner_and_local_order_unchanged=True,
            wave_executed_lengths=[[len(candidate[r][w][1].input_ids) for r in range(6)] for w in range(waves)],
            conditional_raw_gather_calls_per_rank=dict(serial=180*N, parallel=180*waves)))
    zero = fixture([1]*6, [0.]*6)
    assert all(value == 0 for value in advantages_fn(zero).values())
    reduction = paths['reduction'].read_text()
    assert 'dist.all_reduce(bucket, op=dist.ReduceOp.AVG)' in reduction and 'loss_world_size_scale=6, gradient_divisor=6' in reduction
    transport = ast.parse(paths['transport'].read_text())
    local_bytes = next(n.value.value for n in transport.body if isinstance(n, ast.Assign) and any(isinstance(t,ast.Name) and t.id=='LOCAL_BYTES' for t in n.targets))
    assert local_bytes == 2745630720
    for check in checks:
        # Each original full60 pass gathers world6 canonical shards once. Parity
        # plus training forward+backward is three passes per unchanged schedule round.
        check['conditional_allgather_output_bytes_per_rank'] = dict(
            serial=3*6*local_bytes*check['serial_collective_rounds'],
            parallel=3*6*local_bytes*check['parallel_collective_rounds'],
            scope='Logical materialized output bytes, not measured PCIe wire traffic.')
    assert not any(name.split('.')[0] in ('torch','transformers','numpy','pynvml') for name in sys.modules)
    value = dict(schema_version=1, default_off=True, dispatch_allowed=False, hypothesis_only=True,
        CPU_proof=dict(passed=True, seconds=time.monotonic()-began, CPU_core=45, RAM_limit_bytes=512*2**20,
            source_original_functions_compiled_unchanged=['serialized_segment_schedule','rollout_advantages','compaction_denominators','paper_segment_loss'],
            segment_loss_stub_scope='Exact advantage/action/compaction scalar coefficient only; clipped surrogate source retained but no model function or gradient qualified.',
            unequal_episode_call_action_lengths=True, zero_variance_advantages_remain_zero=True, checks=checks),
        original_contract=dict(K=6, combined_cap=32768, population_reward_std=True,
            objective='mean_nonempty_compaction_intervals_mean_policy_tokens', clip_epsilon=.2, KL_coefficient=0.,
            backward_loss_world_scale=6, final_gradient_reduction='single_GPU_AVG', rank_local_average=False,
            gradient_clip='one_original_global_norm_and_clip', optimizer='one_original_genuine_AdamW',
            policy_and_original_action_tokens_and_masks_unchanged=True, original_update_export_reload_gates_unchanged=True),
        conditional_communication=dict(schedule_round_reduction='N / ceil(N/6), at most6; only original raw allgathers and their associated guards/pass setup scale this way.',
            gradient_AVG_calls_unchanged=1, presence_allreduce_calls_unchanged=1,
            wire_traffic_and_bandwidth_and_speedup=None, raw_gathers_per_round_per_rank=180,
            allocator_canonical_raw_slots_unchanged=True),
        heterogeneous_balance='This first candidate preserves original rank ownership and real local order. Different token/action lengths and4090/5090 rates cause wave stragglers; source-based round reduction is not a6x walltime claim. Fit actual length/attention/head costs from the baseline before proposing a separately qualified length-aware reorder.',
        qualification=dict(runtime=False, model_gradient=False, numerical=False, pilot_training_quality=False,
            broader_quality=False, measured_speedup=None),
        next_cost_and_evidence_dependencies=[
            'First close the untouched real baseline K6 capture, all-action parity, genuine Adam/export/reload and useful-FLOP temporal/counter joins.',
            'CPU source-bound routing and collective-order proof on retained real segment metadata before GPU admission; no fresh inference/reroll required for schedule qualification.',
            'Cheap mixed unequal-T resident wave screen using retained represented inputs/incoming gradients; verify all60 raw slots, cohort gate order, finite losses/gradients and peak memory on every rank.',
            'Compare affected full-policy forward/backward and final replicated gradients to retained native and justified higher-precision references; declare tolerances before results. Exact BF16 accumulation order remains a diagnostic.',
            'Bound first GPU screen time/RAM/allocator and original parity output disk from measured segment timing; do not assume3600seconds fits or add Adam before qualification.',
            'Only a promising numerically qualified wave candidate earns matched sustained>=600second learner/whole-cycle and pilot-quality evaluation; preserve original seeds, rewards, objective and accepted baseline cohort.'],
        source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__).resolve(), *paths.values()]},
        framework_model_GPU_Docker_calls=0, admission_minted=False, pinned_sources_modified=False)
    output = Path(__file__).with_suffix('.json')
    with output.open('x') as stream:json.dump(value,stream,indent=2);stream.write('\n')
    print(json.dumps(dict(passed=True, output=str(output), bytes=output.stat().st_size, seconds=value['CPU_proof']['seconds'], qualification=value['qualification'])))


if __name__ == '__main__': main()
