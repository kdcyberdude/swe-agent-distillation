"""CPU proof of the private wave schedule seam, not model gradient evidence."""
import ast
from collections import Counter
from fractions import Fraction
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
from types import FunctionType, SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec); spec.loader.exec_module(value)
    return value


def main():
    assert os.sched_getaffinity(0) == {45} and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    resource.setrlimit(resource.RLIMIT_AS, (512*2**20, 512*2**20)); began = time.monotonic()
    path = HERE / 'baseline32k-large-grpo-cycle-parallel-candidate-v1.py'
    candidate = load(path, 'held_parallel_candidate')
    resident = load(HERE / 'baseline32k-large-grpo-cycle-resident-v2.py', 'original_resident2')
    plan = candidate.load_plan()
    sources = dict(schedule=ROOT/'grpo_workstation_lab/adapters/qat_serial_segment_schedule_v1.py',
        math=ROOT/'benchmarks/resum_training.py', objective=ROOT/'grpo_workstation_lab/adapters/resum_grpo_training_v1.py')
    ns = dict(Segment=plan.StubSegment, Rollout=SimpleNamespace, math=math)
    serial = plan.original_function(sources['schedule'], 'serialized_segment_schedule', ns)
    advantages_fn = plan.original_function(sources['math'], 'rollout_advantages', ns)
    denominators_fn = plan.original_function(sources['math'], 'compaction_denominators', ns)
    def loss(policy, segment, advantage, *, compaction_action_count, compaction_count, chunk_size, clip_epsilon, device):
        assert chunk_size == 128 and clip_epsilon == .2
        return Fraction.from_float(advantage)*segment.action_count/(compaction_action_count*compaction_count)
    ns['old'] = SimpleNamespace(resum=SimpleNamespace(segment_loss=loss,
        verify_adapter_reload=lambda *args, **kwargs: None))
    paper = plan.original_function(sources['objective'], 'paper_segment_loss', ns)
    def configure(name): ns['CONTRACT'] = dict(schedule='one_real_per_round', policy_factory=name)
    ns['configure_policy_factory'], ns['CONTRACT'] = configure, dict(schedule='one_real_per_round')
    def update(): pass
    update = FunctionType(update.__code__, ns, update.__name__)
    learner = SimpleNamespace(update=update)
    for key in ('audit_rollout_parity','backward_segment','_inherited_update','verify_preparation','validate_rollouts'):
        ns[key] = object()  # Identity witnesses only; these functions are never invoked by the bind.
    protected = {key:ns[key] for key in ('paper_segment_loss','audit_rollout_parity','backward_segment',
        '_inherited_update','verify_preparation','validate_rollouts','old')}
    resident.bind_schedule(learner, enabled=True)
    before = ns['serialized_segment_schedule']
    try: candidate.bind(learner, resident)
    except ValueError: pass
    else: raise AssertionError('Candidate bind must be default off')
    assert ns['serialized_segment_schedule'] is before
    candidate.bind(learner, resident, enabled=True)
    assert all(ns[key] is value for key,value in protected.items())
    ns['configure_policy_factory']('original_factory')
    assert ns['CONTRACT']['schedule'] == candidate.SCHEDULE_DESCRIPTION
    checks = []
    for counts,rewards in [([1,2,3,4,5,4],[1.,0.,0.,0.,0.,0.]),
                           ([5,1,7,2,3,8],[1.,0.,1.,0.,1.,0.]),
                           ([1,2,3,4,58,60],[1.,0.,0.,0.,0.,1.])]:
        rollouts = plan.fixture(counts,rewards); advantages = advantages_fn(rollouts)
        den,intervals = denominators_fn(rollouts)
        ns['_GROUP'] = dict(denominators=den,interval_count=intervals)
        baseline = [serial(rollouts,advantages,rank=r,world_size=6) for r in range(6)]
        waves = [ns['serialized_segment_schedule'](rollouts,advantages,rank=r,world_size=6) for r in range(6)]
        N = sum(counts); W = (N+5)//6
        assert all(len(rows)==W for rows in waves)
        def coverage(schedules):
            return Counter((row.rollout_id,id(segment),i) for rows in schedules for row,segment,_,real in rows
                if real for i,active in enumerate(segment.action_mask) if active)
        assert coverage(baseline)==coverage(waves) and all(v==1 for v in coverage(waves).values())
        assert all([id(s) for _,s,_,real in old if real]==[id(s) for _,s,_,real in new if real]
            for old,new in zip(baseline,waves))
        def weighted(schedules):
            return [sum((6*paper(None,r,s,a,None) for r,s,a,_ in rows),Fraction()) for rows in schedules]
        assert weighted(baseline)==weighted(waves)
        assert sum(weighted(baseline))/6==sum(weighted(waves))/6
        assert sum(not real for rows in waves for _,_,_,real in rows)==6*W-N
        # The two actual iterations still describe parity then backward, with correct wave provenance.
        for rank, rows in enumerate(waves):
            rows.iterations=0
            for phase in ('all_action_parity','gradient_accumulation'):
                for wave,row in enumerate(rows):
                    active=resident._active
                    assert active['phase']==phase and active['parallel_wave_index']==wave and active['rank']==rank
                    index=wave*6+rank
                    assert active['original_flat_segment_index']==(index if index<N else None)
                    assert active['useful_action_tokens']==(sum(row[1].action_mask) if row[3] else 0)
                    assert row[3] or wave==W-1
                assert resident._active is None
        checks.append(dict(stub_fixture=True, calls_per_episode=counts, original_calls=N,
            parallel_waves=W, final_padding=6*W-N, exact_action_coverage=True,
            real_rank_ownership_and_order_preserved=True, perrank_scalar_weight_equality=True,
            complete_K6_compaction_denominators_preserved=True,
            same_wave_count_for_all_collective_ranks=True, observer_phase_and_real_padding_metadata_correct=True))
    tree = candidate.worker4_run_tree(); assert len(tree.body)==1 and tree.body[0].name=='run'
    reduction = (HERE/'grpo-fullcycle-large-default-20261011-fullmodel-v1.py').read_text()
    assert 'dist.all_reduce(bucket, op=dist.ReduceOp.AVG)' in reduction
    binding = (HERE/'grpo-fullcycle-large-default-20261011-learner-v1.py').read_text()
    assert '(loss * namespace[\'dist\'].get_world_size()).backward()' in binding
    audit = next(n for n in ast.parse(sources['objective'].read_text()).body
                 if isinstance(n,ast.FunctionDef) and n.name=='audit_rollout_parity')
    audit_source=ast.unparse(audit)
    assert "int(totals[1]) != _GROUP['actions']" in audit_source and "int(totals[2]) != _GROUP['calls']" in audit_source
    decision=next(n.value for n in ast.walk(audit) if isinstance(n,ast.Assign)
        and any(isinstance(t,ast.Name) and t.id=='passed' for t in n.targets))
    expected=ast.parse('math.isfinite(mean) and mean <= .02 and max_error <= .10',mode='eval').body
    assert ast.dump(decision)==ast.dump(expected)
    r=subprocess.run([sys.executable,str(path)],capture_output=True,text=True,timeout=3)
    assert r.returncode==0 and json.loads(r.stdout)['default_off'] is True
    assert not any(n.split('.')[0] in ('torch','transformers','numpy','pynvml') for n in sys.modules)
    value=dict(schema='parallel_real_segment_private_integration_CPUproof_v1',passed=True,
        seconds=time.monotonic()-began,CPU_core=45,RAM_limit_bytes=512*2**20,
        default_off=True,worker4_inverse_outside_one_private_bind=True,
        protected_original_objective_density_backward_update_and_cleanup_function_identities=True,
        original_all_action_parity_count_and_error_limits_unchanged=True,checks=checks,
        collective_review=dict(equal_wave_count=True, original_full60_raw_gathers_per_pass_unchanged=True,
            parity_finite_MIN_perwave=True, final_parity_SUM_MAX_object_fanin_once=True,
            backward_finite_MIN_perwave=True, loss_multiplier=6, partial_local_call_average=False,
            gradient_AVG_once_after_all_waves=True, rank0_FP32_norm_then_broadcast_unchanged=True,
            original_global_clip_oneAdam_export_reload_barriers_unchanged=True,
            head_chunks='Original selected-head source has no explicit distributed collective per128action chunk; injected FSDP/autograd ordering with unequal rows remains an actual GPU-screen dependency.',
            runtime_deadlock_freedom_qualified=False),
        planned_GPU_screen=dict(dispatch_admitted=False, after_original_baseline_closure_only=True,
            scope='No-Adam partial-gradient diagnostic on the first six canonical real segments with genuine complete-K6 q/advantages/compaction denominators; compare original six serial rounds vs one six-real wave from the same immutable base/adapter. Then test the prescribed final incomplete wave if needed.',
            allocation='Exclusive GPUs0–5, physicalGPU6 excluded, original resident factory/default allocator and all60 layers.',
            dependencies=['Actual first-segment cost screen timing to set a bounded affordable control/candidate cost; no scaling-based fit certificate.',
                'Fresh separately reviewed operation/source/input/lease/resource admission; no original worker4 AP reuse.',
                'Retain all220 native/candidate mean-reduced partial gradients, represented inputs, behavior q and incoming clipped-surrogate derivative; check finite/missing gradients, all60 raw gather/retirement/cohort order and peaks on every rank.',
                'Declare justified comparison tolerances before GPU results; matching higher-precision affected-operation references and existing retained numerical evidence may be reused only for represented inputs/incoming gradients they cover. Exact hashes are diagnostics, no scalar fixture establishes model-gradient accuracy.',
                'Measure scoped phase walltimes and complete pass timelines, separately record passive-counter overhead/gaps. No sustained/fullcycle MFU or speedup claim from this screen.',
                'Only a promising qualified candidate earns complete-K6 all-action parity, real Adam/export/reload and matched sustained>=600s whole-cycle/quality measurement.']),
        sustained_milestone_measurement=dict(required_seconds_after_warmup=600,
            required_one_minute_windows=10, MFU_thresholds_percent=[10,15,20,25],
            whole_average_and_every_window_must_pass=True,
            scope='Per-GPU and aggregate useful FLOPs, MFU, memory/interconnect bandwidth and power over the same complete-recipe interval, including rollout prefill/decode, reward, learner, communication, tools and waits.',
            full_context_cap=32768, combined_prompt_plus_generation=True,
            short_diagnostic_or_learner_only_milestone_claim_allowed=False),
        runtime_qualified=False,numerical_qualified=False,performance_qualified=False,
        pilot_training_quality_qualified=False,broader_quality_qualified=False,
        optimizer_steps=0,complete_cycles=0,MFU=None,GPU_framework_Docker_calls=0,
        admission_or_queue_minted=False,pinned_sources_modified=False,
        source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
            [Path(__file__).resolve(),path,candidate.PLAN,*sources.values(),
             HERE/'baseline32k-large-grpo-cycle-worker-v4.py',HERE/'baseline32k-large-grpo-cycle-learner-v3.py',
             HERE/'baseline32k-large-grpo-cycle-resident-v2.py',
             HERE/'grpo-fullcycle-large-default-20261011-learner-v1.py',
             HERE/'grpo-fullcycle-large-default-20261011-fullmodel-v1.py',
             ROOT/'grpo_workstation_lab/adapters/qat_bf16_softcap_logprobs_v1.py']})
    output=Path(__file__).with_suffix('.json')
    with output.open('x') as stream:json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps(dict(passed=True,output=str(output),seconds=value['seconds'],runtime_qualified=False)))


if __name__=='__main__':main()
