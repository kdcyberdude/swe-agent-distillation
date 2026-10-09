"""Default-off independently selected next TRAIN task; no outcome-based selection."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
INDEX=ROOT/'benchmarks/task_ids.json'
CONTRACT=ROOT/'grpo_workstation_lab/configs/evaluation_contract_v2.json'
DATA=ROOT/'data/tasks.jsonl'
PREVIOUS_TASK=5
OUTPUT=HERE/'grpo31-base-remaining-independent-TRAIN-K6-resume-20261008-prespec-v1.json'


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def prescribe():
    indices=json.loads(INDEX.read_text());contract=json.loads(CONTRACT.read_text())
    for relative,digest in contract['source_sha256'].items():
        if relative in ('benchmarks/task_ids.json','data/tasks.jsonl') and sha(ROOT/relative)!=digest:
            raise ValueError('Original task index/dataset changed')
    train={task['instance_id']:(cluster['cluster_id'],task) for cluster in contract['partitions']['train'] for task in cluster['tasks']}
    candidates=[(number,instance) for number,instance in enumerate(indices,1) if number>PREVIOUS_TASK and instance in train]
    if not candidates:raise ValueError('An independent next canonical TRAIN task required')
    number,instance=min(candidates);cluster,task=train[instance]
    if task['task_number']!=number:raise ValueError('Canonical one-based TRAIN task index mismatch')
    excluded={task['instance_id'] for partition in ('validation','test') for cluster in contract['partitions'][partition] for task in cluster['tasks']}
    if instance in excluded:raise ValueError('Held-out task cannot be used for the new training group')
    matches=[]
    with DATA.open('rb') as stream:
        for line_number,line in enumerate(stream,1):
            value=json.loads(line)
            if value['instance_id']==instance:matches.append((line_number,line,value))
    if len(matches)!=1:raise ValueError('One exact original dataset task required')
    line_number,line,row=matches[0]
    return dict(schema='grpo31_independent_original_TRAIN_K6_prespec_v1',status='HELD_ORIGINAL_K6_TRAIN_PRESPEC_ONLY',
        default_off=True,dispatch_admitted=False,optimizer_admission=False,full_cycle_admission=False,quality_admission=False,
        selection_rule='Smallest canonical one-based task number greater than original task#5 that belongs to the frozen evaluation_contract_v2 TRAIN partition.',
        selection_inputs_only=['canonical task index','frozen TRAIN partition','original dataset row'],
        actual_or_historical_outcomes_read=False,rewards_selected_or_fabricated=False,variance_assumption=False,
        selection_trigger='This independently prescribed complete real group is held for a genuine update if the original task#5 group has zero population reward variance; dispatch remains root-owned. A second zero-variance group also skips the optimizer unchanged.',
        task_number=number,instance_id=instance,partition='train',cluster_id=cluster,task_contract=task,
        dataset_row=dict(path=str(DATA),sha256=sha(DATA),line_number=line_number,raw_line_sha256=hashlib.sha256(line).hexdigest(),
            instance_id=row['instance_id'],repo=row.get('repo'),base_commit=row.get('base_commit')),
        distinct_from_validation_and_test=True,heldout_quality_measurement_pending=True,
        seeds=list(range(2026092900,2026092906)),group_size=6,all_six_original_attempts_still_denominator=True,
        objective=dict(episode_timeout_seconds=1800,max_steps=60,combined_context_tokens=32768,max_output_tokens_per_call=2048,
            compaction_threshold=24576,rendered_memory_max_tokens=8192,safety_margin=256,retry_count=0,
            reward_normalization='population_std_per_complete_K6_group',objective_normalization='mean_nonempty_compaction_intervals_mean_policy_tokens',
            clip_epsilon=.2,KL_coefficient=0,learning_rate=1e-5,maximum_optimizer_steps_per_fresh_complete_group=1),
        policy=dict(version='base',alias='gemma-4-31b-it-qat-w4a16-ct',checkpoint='kaggle:google/gemma-4/other/gemma-4-31b-it-qat-w4a16-ct/2',
            base_checkpoint_sha256='1b9b1d622a93f02c0d33f98e502f233b5d707443af6ddc464ed0bf5498506c20'),
        attempts=[dict(attempt_index=index,seed=2026092900+index,instance_id=instance,
            rollout_id='GRPO31TRAIN'+instance.upper().replace('_','')+'OCT08SEED'+str(index)+'A',
            reset_independently=True,ACTING_and_SUMMARY_owner_epochs_must_be_distinct_and_actual=True,
            real_original_grader_reward_required=True,all_original_calls_actions_masks_and_raw_q_required=True,
            earned_CURRENT_native_head_and_root_source_export_required=True) for index in range(6)],
        bounded_cost_prespec=dict(each_collection=dict(GPUs=[2,3,4,5],CPU_threads=21,RAM_GiB=144,maximum_seconds=3600),
            CPU_binding=dict(threads=1,RAM_GiB=2,maximum_seconds=120),
            conditional_one_update=dict(GPUs=[0,1,2,3,4,5],CPU_threads=24,RAM_GiB=192,maximum_seconds=3600,current_memory_fit_required=True),
            conditional_fresh_restore=dict(GPUs=[0,1,2,3,4,5],CPU_threads=24,RAM_GiB=192,maximum_seconds=1800,optimizer_steps=0),
            conditional_updated_actor_CURRENT_handoff=dict(GPUs=[2,3,4,5],CPU_threads=21,RAM_GiB=144,maximum_seconds=3600),
            decision='Retain the entire six-attempt real TRAIN group without outcome selection. Mixed genuine rewards permit the original one-step learner gate; identical rewards terminate this group with zero optimizer steps. Historical timing never guarantees current fit.'),
        execution_preparation_complete=False,pending_before_any_dispatch=['Root decision after original group completion',
            'Separate task#'+str(number)+' collector/binder/learner source-route and source-review packet',
            'Current boot/model/source and exact GPU/CPU/owner leases','No prior task#5 attempt/reward/provenance reused as this group'],
        summary_density_qualified=False,independent_full_policy_forward_qualified=False,
        source_sha256={str(path):sha(path) for path in (INDEX,CONTRACT,DATA,Path(__file__))})


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--prepare',action='store_true');args=parser.parse_args()
    if not args.prepare:
        print('{"status":"DEFAULT_OFF","outcome_reads":0,"GPU_calls":0,"optimizer_steps":0}');return
    began=time.monotonic();os.sched_setaffinity(0,{46});resource.setrlimit(resource.RLIMIT_AS,(2*2**30,2*2**30))
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('TRAIN prespec110s')));signal.alarm(110)
    value=prescribe();value['CPU_resources']=dict(affinity=sorted(os.sched_getaffinity(0)),wall_seconds=time.monotonic()-began,
        peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,GPU_HTTP_framework_optimizer_calls=0)
    with OUTPUT.open('x') as stream:json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps(dict(path=str(OUTPUT),sha256=sha(OUTPUT),task_number=value['task_number'],instance_id=value['instance_id'])))


if __name__=='__main__':main()
