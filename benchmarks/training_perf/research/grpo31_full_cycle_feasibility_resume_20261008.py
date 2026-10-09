"""Default-off source-only feasibility; never starts a model, service or task."""
import argparse
import ast
from datetime import datetime,timezone
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import signal
import time
from types import SimpleNamespace

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
ADAPTERS=ROOT/'grpo_workstation_lab/adapters'
ORCHESTRATION=ROOT/'grpo_workstation_lab/orchestration'
RECOVERY=HERE/'grpo31-genuine-CPU-recovery-resume-20261008-result-v3.json'
RECOVERY_SHA='7307ad4fd95a33f058a7e1f5407a2702791ca9918a2cdb3b256e74128ba39a96'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ref(path,name,needles):
    source=path.read_text();tree=ast.parse(source)
    nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name]
    if len(nodes)!=1 or not all(text in ast.get_source_segment(source,nodes[0]) for text in needles):
        raise ValueError('Original source contract changed: '+str(path)+':'+name)
    n=nodes[0]
    return {'path':str(path),'sha256':sha(path),'function':name,'line':n.lineno,'end_line':n.end_lineno,'checked_text':needles}


def report():
    if sha(RECOVERY)!=RECOVERY_SHA:raise ValueError('Admitted archived recovery changed')
    recovery=json.loads(RECOVERY.read_text())
    if not (recovery['status']=='ARCHIVED_ONE_ATTEMPT_POSTCOLLECTION_AND_ACTING_NATIVE_DENSITY_RECOVERED'
        and recovery['all_agent_calls']==21 and recovery['all_agent_actions']==9821 and recovery['resolved'] is True
        and recovery['summary_calls']==0 and recovery['same_attempt_counted_once'] is True
        and recovery['original_GPU_completion_promoted'] is False):raise ValueError('Exact single-attempt recovery scope changed')
    refs={
        'original_build':ref(ORCHESTRATION/'launch_fresh_grounded_K6_parent_v1.py','build',
            ['range(args.seed_base, args.seed_base + 6)','"--max-steps", "60"','"--max-output-tokens", "2048"','(6 // args.parallel_attempts) * (args.episode_seconds + 180) + 300']),
        'original_episode':ref(ADAPTERS/'fresh_grounded_K6_group_entry_v1.py','validate_episode',
            ['"max_steps": 60','"context_window": 32768','"compaction_threshold": 24576','segments = prepare(','"all_agent_cases": cases']),
        'original_attempt':ref(ADAPTERS/'fresh_grounded_K6_group_entry_v1.py','run_attempt',
            ['manifest["episode_timeout_seconds"] + 120','run_bounded(row["argv"]','AttemptDockerCleanup()(run)']),
        'original_group_assembler':ref(ADAPTERS/'fresh_grounded_K6_group_entry_v1.py','main',
            ['len({result["rollout_id"] for result in results}) == 6','len({tuple(result["snapshot_identity"]) for result in results}) == 1','len(ids) == len(set(ids))','records_from_binding(group']),
        'original_records':ref(ADAPTERS/'resum_grpo_training_v1.py','records_from_binding',
            ['len(episodes) != 6',"episode.get('recovered_capture_receipt', episode)","episode['reward'] != int(episode['resolved'])","'old_logprobs': [None] * len(c['prompt']) + c['server_scores']"]),
        'V5_single_binding_parser':ref(ADAPTERS/'resum_grpo_training_native_value_v1.py','verify_native_values',
            ["binding = capture.validate_binding(proof['binding'])","proof.get('original_behavior_scores_replaced') is not False","sum(len(value) for value in values.values()) != _GROUP['actions']"]),
        'head_values':ref(ADAPTERS/'resum_grpo_training_native_value_v4.py','independent_head_values',
            ["verified['verified_policy'] != binding['policy']","verified['policy_unchanged_single_update_required'] is not True"]),
        'V6_bundle':ref(ADAPTERS/'PP1_three_actor_binding_v1.py','validate_bundle',
            ["len(bundle.get('actors', [])) == 3","binding['policy']['version'] != 'base'","binding['summary'] == actors[0]['summary']"]),
        'V6_case_epoch':ref(ADAPTERS/'PP1_three_actor_binding_v1.py','case_binding',
            ["case['acting_binding_sha256'] == binding_sha(binding)","item['acting_binding_sha256'] == case['acting_binding_sha256']"]),
        'current_lifetime':ref(HERE/'grpo31_genuine_supervisor_resume_20261008.py','lifetime_gate',
            ['now+2040+15+120+120+45','SERVICE_LIFETIME','GLOBAL_DEADLINE']),
        'current_index':ref(HERE/'grpo31_genuine_episode_entry_resume_20261008.py','main',
            ["args.index==manifest['bounded_attempt_index']==0","len(manifest['episodes'])==6"]),
        'genuine_live_vs_archive':ref(HERE/'grpo31_genuine_authority_resume_20261008.py','validate_binding',
            ['for name,role,indices,ranks','if live:common.service_gate(binding,name)']),
        'one_step':ref(ADAPTERS/'resum_grpo_training_native_value_v1.py','guarded_optimizer_step',
            ['_OPTIMIZER_STEPS != 0','set(flat) != set(_NATIVE_VALUES)','optimizer.step()']),
        'population_advantages':ref(ROOT/'benchmarks/resum_training.py','rollout_advantages',
            ['sum((r.reward - mean) ** 2 for r in group) / len(group)','if std > 0 else 0.0']),
        'zero_variance_before_execution':ref(ADAPTERS/'qat_recomputed_serial_update_v1.py','update',
            ['if not any(advantages.values()):','"zero_variance_skip"','if args.preflight:']),
        'V4_restore_kind':ref(ADAPTERS/'resum_native_K6_restore_only_v1.py','preflight',
            ["runtime['kind'] == 'resum_grpo_training_native_value_v4'",'learner.verify_preparation']),
        'V6_restore_kind':ref(ADAPTERS/'resum_native_K6_restore_only_v2.py','checkpoint_identity',
            ['metadata[\'contract\'] == contract == learner.CONTRACT','learner.verify_resume']),
    }
    node=next(n for n in ast.parse((ROOT/'benchmarks/resum_training.py').read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='rollout_advantages')
    tree=ast.Module(body=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0),node],type_ignores=[])
    namespace={'math':math};exec(compile(ast.fix_missing_locations(tree),'original_population_advantages_source','exec'),namespace)
    for pattern in range(64):
        rows=[SimpleNamespace(task_id='math-only',rollout_id=str(i),reward=float(bool(pattern&(1<<i)))) for i in range(6)]
        values=list(namespace['rollout_advantages'](rows).values())
        if pattern in (0,63):assert values==[0.]*6
        else:assert abs(sum(values))<1e-12 and abs(sum(x*x for x in values)/6-1)<1e-12
    queue_source=(ROOT/'benchmarks/training_perf/gpu_queue.py').read_text()
    assert '(("cpu_threads", 32), ("timeout_seconds", 3600))' in queue_source
    seeds=list(range(2026092900,2026092906))
    phases=[
        {'phase':'CPU authoritative reuse and cross-epoch handoff','CPU_threads':2,'RAM_GiB':2,'seconds':120,'GPU_calls':0,
         'required':'Persist original recovered attempt0 all_agent_cases and exact CURRENT-head proof in new immutable source-bound artifacts, then test duplicate/missing/seed/owner/policy/reward/mask rejection of the per-attempt binder. No repeated head numerical scan if exact earned rows/receipts are unchanged.'},
        {'phase':'original attempt1 bridge diagnostic','gpus':[2,3,4,5],'CPU_threads':21,'RAM_GiB':144,'seconds':3600,
         'inner_service_seconds':3300,'service_stop_seconds':30,'controller_seconds':3500,'attempt_seconds':1800,
         'episode_controller_seconds':2040,'episode_stop_seconds':120,'Docker_cleanup_seconds':120,'seed':seeds[1],
         'decision':'Does an original real second seed close and persist all cases/native-head provenance into the predeclared two-epoch partial-group bridge? This is more useful than another standalone attempt without learner-compatible handoff.'},
        {'phase':'original attempts2..5, conditional on successful bridge','gpus':[2,3,4,5],'CPU_threads':21,'RAM_GiB':144,
         'jobs':4,'seconds_each':3600,'seeds':seeds[2:],'optimizer_steps':0,'no_task_shortening':True},
        {'phase':'complete K6/real reward variance admission','CPU_threads':2,'RAM_GiB':2,'seconds':120,'GPU_calls':0,
         'condition':'All6 exact independent seed/reset IDs, same BASE checkpoint/source/snapshot/grader, all raw actions/masks/compaction intervals, per-call immutable owner epochs and strict original p/q gates. Zero variance exits honestly; no optimizer/version/export claim.'},
        {'phase':'one original group learner update/atomic export','gpus':list(range(6)),'all6_exclusive':True,'CPU_threads':24,'RAM_GiB':192,'seconds':3600,
         'GPU_memory_scope':'Current per-board root caps and lease check required; old23GiB+0.4GiB=23961.6MiB reservation exceeds both23552MiB outer and22528MiB inner4090 caps and is not a current fit proof.',
         'condition':'Genuine nonzero population variance, all6 source-admitted CURRENT-head case bindings, original factory25/FSDP6/CPUactivation/checkpoint/LoRA/AdamW/clip math and one consumed group. Historical2534.728s closed update suggests conditional fit, not a new guarantee; do not split incomplete accumulation using ordinary optimizer checkpoint.'},
        {'phase':'fresh zero-step restore','gpus':list(range(6)),'all6_exclusive':True,'CPU_threads':24,'RAM_GiB':192,'seconds':1800,
         'condition':'New explicit source/contract facade for actual published sequential-epoch learner kind; original full adapter, all6 Adam/RNG/history and retained original full-call score restoration. Old V4/V6 source-kind gates cannot be silently relabeled.'},
        {'phase':'updated actor resident synchronization and closure','gpus':[2,3,4,5],'CPU_threads':21,'RAM_GiB':144,'seconds':3600,
         'condition':'Fresh exact alias/checkpoint/selected resident nonzero adapter bytes and original body/head/request joins; full32kcapacity remains separate from density. Existing900s actor phase had timeout evidence, so use original bounded dual-service3600 envelope rather than claim900 fits.'},
    ]
    path_a={'status':'NOT_READY_QUEUE_AND_LIFETIME_CHANGE_REQUIRED','mathematical_objective_change':False,
        'semantics':'One new fixed BASE acting+summary epoch for all6 original independent task resets. Closed archived attempt0 cannot be rebound to that new epoch; exclude it from the new group, retain its spent cost and count it once only in its archival group.',
        'original_serial_collector_timeout_seconds':6*(1800+180)+300,
        'conservative_owner_envelope_seconds':{'prelaunch':100,'two_service_launches':30,'startup_capacity_reservation':900,
            'six_episode_controllers':6*2040,'six_episode_launches':6*15,'six_episode_hardstops':6*120,
            'six_Docker_cleanup_allowances':6*120,'final_owned_service_drain':45,'sum':14845},
        'proposed_total_external_ceiling_seconds':15000,'original_episode_1800_maxsteps60_32768_unchanged':True,
        'blockers':['Current queue rejects timeout>3600; holding services across ordinary queued jobs without continuous leases is not equivalent.',
            '3300s services/3500s controller cannot guarantee six1800s episodes; all child/controller/lease deadlines need one reviewed hard envelope.',
            'Numeric observer131072rows/160MiB is per healthy one-attempt envelope. Six healthy attempts estimate6*125056=750336rows and need a new declared per-request retention budget, not dropped rows or an unchecked sixfold file-cap claim.',
            'Single actor max_num_seqs1 plus6Docker parallel mode would require31CPU with present services, exceeding26; greater concurrency is not an unmodified cost shortcut.'],
        'resource_CPU_threads':21,'resource_RAM_GiB':144,'recommendation':'Larger engineering/time authorization is disproportionate before the small authoritative per-attempt bridge is proven.'}
    path_b={'status':'PREFERRED_SOURCE_BRIDGE_REQUIRED','mathematical_objective_change':False,
        'provenance_contract_change':True,'scope':'Exactly6 prespecified BASE episodes from explicitly distinct closed/live service epochs; same immutable checkpoint/source and all original raw/native gates. No fabricated common epoch.',
        'first_attempt_reuse':{'path':str(RECOVERY),'sha256':RECOVERY_SHA,'seed':seeds[0],'attempt_index':0,
            'all_agent_calls':21,'all_agent_actions':9821,'reward':1,'resolved':True,'summary_calls':0,
            'new_rollouts':0,'original_GPU_failure_retained':True,'same_attempt_counted_once':True,
            'cases_and_native_CURRENT_proof_export_still_required':True},
        'minimum_source_work':['Append specific collector kwdefaults fix preserving original task_id/rollout_id defaults and exact validation body, and index0→explicit requested index with six seed rows unchanged.',
            'Append immutable per-attempt BASE actor+summary binding bundle with attempt→epoch SHA, original PID/startticks/invocation/currentboot, closure/source/capacity/resident identities; archive validation never queries an expired handle as live.',
            'Copy original K6 group/records invariants and flatten original per-episode cases once; no failed attempt exclusion, duplicate call, changed seed, grader/source normalization or raw behavior replacement.',
            'Append native parser typed epoch-selection branch patterned after V6, preserving V5 math/HEAD_MODE and every density/coverage gate. V6 fixed three UPDATED actors/common summary is not reusable unchanged.',
            'Append new source/registry/checkpoint-kind admission and matching fresh restore facade. Keep current/native surrogate input-VJP disclosure and original nonzero/one-step/atomic publication checks unchanged.'],
        'phases':phases,'remaining_five_collection_wall_ceiling_seconds':5*3600,
        'remaining_GPU_phase_sum_ceiling_seconds':5*3600+3600+1800+3600,
        'existing_actual_collection_and_recovery_cost_in_fullcycle_denominator':True,
        'CURRENT_density_extra_GPU_replay_required':False,
        'CURRENT_density_reuse_condition':'All represented actions and raw independent pre-sampling head/current rows bind unchanged policy/weights/source and exact original owner epoch; all9821 admitted only for attempt0. Missing later p evidence requires a separate diagnostic, never q substitution.',
        'reward_variance_guarantee':False,'zero_variance_terminal':'All0 or all1 original binary rewards have zero advantages; preserve zero optimizer/scheduler/version updates and report the fixed group honestly. Do not select a failed reward or change K/seed/task/tolerances.'}
    paths=[Path(row['path']) for row in refs.values()]+[Path(__file__),RECOVERY,
        HERE/'grpo31-genuine-episode-resume-20261008-preparation-v5.json',HERE/'grpo31-genuine-episode-resume-20261008-source-packet-v2.json',
        HERE/'grpo31_genuine_supervisor_v5_resume_20261008.py',HERE/'grpo31_genuine_episode_entry_v3_resume_20261008.py',
        HERE/'grpo31_genuine_CPU_recovery_v3_resume_20261008.py',ADAPTERS/'resum_grpo_training_native_value_v5.py',
        ADAPTERS/'resum_grpo_training_native_value_v6.py',ROOT/'benchmarks/training_perf/gpu_queue.py']
    return {'schema':'grpo31_original_full_cycle_source_feasibility_v1','created_utc':datetime.now(timezone.utc).isoformat(),
        'status':'SOURCE_BOUND_SEQUENTIAL_EPOCH_ROUTE_PREFERRED_NOT_RUNTIME_ADMITTED','default_off':True,
        'task':{'task_number':5,'instance_id':'fastapi_14301','partition':'train'},'seeds':seeds,'K':6,
        'original_contract':{'episode_seconds':1800,'max_steps':60,'max_output_tokens':2048,'combined_tokens':32768,
            'compaction_threshold':24576,'summary_output_tokens':2048,'rendered_memory_tokens':8192,'retry_count':0,
            'reward':'original binary external grader resolved','normalization':'population standard deviation of completeK6','clip_epsilon':.2,
            'learning_rate':1e-5,'grad_clip':1.,'one_update_per_fresh_nonzero_group':True,'same_group_reuse':False,
            'native_pq_mean_limit':.02,'native_pq_max_limit':.10,'native_current_shared_backbone_head_not_independent_full_policy':True},
        'path_A':path_a,'path_B':path_b,'source_refs':refs,'source_sha256':{str(p):sha(p) for p in set(paths)},
        'CPU_math_checks':{'all64_binary_K6_reward_patterns':True,'all0_all1_zero_advantages':True,'mixed_patterns_zero_mean_unit_population_variance':True,
            'synthetic_math_only_not_rewards_or_training':True},
        'measurement_requirements':{'fullcycle_time':'Actual archived setup/capture/recovery + remaining5real attempts + all handoffs/learner/export/restore/activation/owned closure, including charged gaps; no overlapping inclusive time sum.',
            'energy':'Record per-phase boundary NVML counters and actual board scope; absent continuous boundaries leave wholecycleJ null. Planning cap=phase seconds times sum of source-bound actual board power limits; no TDP or missing-energy invention.',
            'concurrent_diagnostics':'Per-phase cost observations may coexist with disjoint diagnostics; controlled whole-cycle performance requires declared sharedhost/PCIe/CPU/thermal isolation.',
            'denominators':'Six attempts, at most1genuine update, actual actions/input processed tokens separately; one resolved task is not group variance or heldout improvement.'},
        'full_cycle_baseline_measured':False,'optimizer_admitted':False,'quality_admitted':False,'hardware_limit_proven':False,
        'GPU_calls':0,'service_calls':0,'new_task_calls':0,'new_density_rows_assessed':0,'framework_imports':0}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--analyze-source',action='store_true');parser.add_argument('--output',type=Path);args=parser.parse_args()
    if not args.analyze_source:print('{"status":"DEFAULT_OFF_SOURCE_ONLY","GPU_calls":0,"service_calls":0}');return
    if not args.output:parser.error('Explicit new output required')
    began=time.monotonic();assert len(os.sched_getaffinity(0))<=2
    resource.setrlimit(resource.RLIMIT_AS,(2*2**30,2*2**30));signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('CPU source120s')));signal.alarm(120)
    result=report();result['CPU_resources']={'affinity':sorted(os.sched_getaffinity(0)),'wall_seconds':time.monotonic()-began,
        'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024}
    with args.output.open('x') as stream:json.dump(result,stream,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps({'status':result['status'],'GPU_calls':0,'CPU_resources':result['CPU_resources']}))


if __name__=='__main__':main()
