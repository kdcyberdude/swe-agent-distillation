"""Typed earned0..4 prefix; raw4 canonical recovery never rewrites its actor epoch."""
import argparse
import copy
import json
import os
from pathlib import Path
import resource
import signal
import time

from e2b_graph_cycle_resume_epoch_group_resume_20261008 import geometry, pinned, policy, require, sha, SEEDS

HERE = Path(__file__).resolve().parent
EARNED_SHA = '3329fceeedbc8da40ce12735210262246585df786f577c238c37739b18edab9b'
RECOVERY_WORKER_SHA = '6a1cbd5c55ea6b5d5da7c3fd1524a2a9aa15e32f2503bf62b4ff0bfe24207ecc'


def assemble(links):
    earned, recovered = pinned(links['earned0to3']), pinned(links['raw4_recovery'])
    require(links['earned0to3']['sha256'] == EARNED_SHA
            and earned['schema'] == 'e2b_graph_pending_collectors_independent_readout_v1'
            and earned['status'] == 'PARTIAL_PENDING_COLLECTORS_FAILURE_RETAINED'
            and earned['completed_indices'] == [0,1,2,3] and earned['pending_indices'] == [4,5]
            and earned['original_semantic_readout']['owned_cleanup_verified'] is True,
            'Only original root-earned closed0..3 authority may bind this prefix')
    require(recovered['schema'] == 'e2b_graph_archived_patch_collection_recovery_v1'
            and recovered['status'] == 'ARCHIVED_REAL_ATTEMPT4_CANONICAL_FALSE_AND_ALL_RAW_Q_RECOVERED'
            and recovered['worker_sha256'] == RECOVERY_WORKER_SHA
            and recovered['earned0to3'] == links['earned0to3']
            and recovered['original_GPU_receipt_status'] == 'FAILED_RETAINED'
            and recovered['record_counted_once'] is True
            and recovered['new_rollouts_GPU_HTTP_Docker_or_optimizer_calls'] == 0
            and recovered['original_8192_learner_guard_unchanged'] is True
            and recovered['whole_cycle_or_update_or_quality_qualified'] is False
            and recovered['automatic_promotion'] is False
            and recovered['common_policy'] == earned['common_policy']
            and recovered['logical_cycle_id'] == earned['logical_cycle_id'],
            'Specific original raw4 recovery required; partial group is not update admission')
    actual_plan = pinned(links['raw4_admitted_plan'])
    require(recovered['plan_sha256'] == links['raw4_admitted_plan']['sha256']
            and actual_plan['dispatch_admitted'] is True and actual_plan['default_off'] is False
            and actual_plan['worker_sha256'] == RECOVERY_WORKER_SHA
            and actual_plan['earned0to3'] == links['earned0to3']
            and actual_plan['canonical_regrade'] == recovered['canonical_regrade'],
            'Root-admitted raw4 recovery source/earned canonical receipt differs')
    require(recovered['original_semantic_checks']['attempt_index'] == 4
            and recovered['original_semantic_checks']['seed'] == SEEDS[4]
            and recovered['original_semantic_checks']['reward'] == 0.
            and recovered['original_semantic_checks']['real_tool_grader_and_all_q_verified'] is True
            and recovered['eight_step_checks']['attempt_index'] == 4
            and recovered['eight_step_checks']['model_calls'] == 8
            and len(recovered['all_graph_and_committed_calls']) == 8,
            'Every raw4 acting call/real false reward/step/graph witness required')
    require(0 < recovered['CPU']['wall_seconds'] <= 110 and len(recovered['CPU']['affinity']) == 1
            and recovered['CPU']['maximum_RSS_bytes'] <= 2*2**30,
            'Original source-pinned raw recovery bounded CPU receipt required')
    epochs = copy.deepcopy(earned['epochs'])
    epoch = next(e for e in epochs if e['actor_identity'] == recovered['same_actual_actor_epoch'])
    require(epoch['closed_owned_cleanup_verified'] is True
            and epoch['epoch_id'] == sha(Path(earned['operation']['job'])/'receipt.json'),
            'Raw4 must keep the exact actual closed collector3 actor epoch')
    entries = copy.deepcopy(earned['records'])
    require([row['attempt_index'] for row in entries] == [0,1,2,3], 'Missing/duplicate original prefix row')
    entries.append({**recovered['record_summary'], 'record':recovered['recovered_record'],
                    'epoch_id':epoch['epoch_id'], 'actor_identity':epoch['actor_identity'],
                    'qualification_authority':links['raw4_recovery']})
    resets, rollouts = set(), set()
    known = {e['epoch_id']:e for e in epochs}
    require(len(known) == len(epochs) == 2, 'Two actual earned actor epochs required')
    for index, entry in enumerate(entries):
        require(entry['attempt_index'] == index and entry['seed'] == SEEDS[index]
                and entry['epoch_id'] in known, 'Foreign/duplicate/missing index or seed')
        actual = known[entry['epoch_id']]
        require(actual['closed_owned_cleanup_verified'] is True
                and entry['actor_identity'] == actual['actor_identity']
                and policy(entry['actor_identity']) == earned['common_policy'],
                'Attempt cannot be rebound to a fake common epoch or changed initial policy')
        record = pinned(entry['record'])
        summary = geometry(record,index,entry['actor_identity'],earned['logical_cycle_id'])
        require(all(entry[key] == value for key,value in summary.items()), 'Earned immutable record geometry differs')
        require(summary['reset_id'] not in resets and summary['rollout_id'] not in rollouts,
                'Actual attempt/reset/rollout counted twice')
        resets.add(summary['reset_id']); rollouts.add(summary['rollout_id'])
    return {'schema':'e2b_graph_same_initial_policy_prefix5_v1','authorities':links,
        'logical_cycle_id':earned['logical_cycle_id'],'common_policy':earned['common_policy'],
        'epochs':epochs,'records':entries,'completed_indices':list(range(5)),
        'pending_indices':[5],'pending_seeds':[SEEDS[5]],'actual_real_rewards':[r['reward'] for r in entries],
        'all_six_records_complete':False,'genuine_nonzero_variance_group_observed':False,
        'learner_ceiling_admitted':False,'optimizer_or_quality_qualified':False,
        'original_GPU_and_exit1_only_qualification_failures_retained':True,
        'record_counting':'Original0..4 once each; raw4 keeps collector3 actual epoch and separately qualified real canonical false receipt; no density normalization or epoch rebinding.'}


def validate_prefix(prefix):
    expected = assemble(prefix['authorities'])
    require({key:value for key,value in prefix.items() if key != 'CPU'} == expected,
            'Typed prefix5 differs from its exact immutable authorities')
    return prefix


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',action='store_true');parser.add_argument('--plan',type=Path)
    parser.add_argument('--output',type=Path);args=parser.parse_args()
    if not args.run:
        print(json.dumps({'dispatch_admitted':False,'GPU_HTTP_Docker_framework_calls':0}));return
    require(args.plan and args.output and not args.output.exists(), 'Fresh exact root prefix admission required')
    plan=json.loads(args.plan.read_text())
    require(plan['dispatch_admitted'] is True and plan['default_off'] is False
            and plan['worker_sha256'] == sha(__file__) and len(os.sched_getaffinity(0))==1
            and os.environ.get('CUDA_VISIBLE_DEVICES','')=='', 'Bounded CPU-only source-pinned prefix admission required')
    for path,digest in plan['source_sha256'].items(): require(sha(path)==digest,'Prefix source changed:'+path)
    began=time.monotonic()
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Prefix110s')))
    signal.setitimer(signal.ITIMER_REAL,110)
    result=assemble(plan['authorities'])
    result['CPU']={'wall_seconds':time.monotonic()-began,'CPU_affinity':sorted(os.sched_getaffinity(0)),
                   'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                   'framework_GPU_HTTP_Docker_calls':0}
    require(result['CPU']['wall_seconds']<=110 and result['CPU']['peak_RSS_bytes']<=2*2**30,'Prefix cost/RAM exceeded')
    with args.output.open('x') as stream:json.dump(result,stream,indent=2,allow_nan=False);stream.write('\n')
    signal.setitimer(signal.ITIMER_REAL,0)


if __name__=='__main__':main()
