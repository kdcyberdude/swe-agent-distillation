"""CPU44 source-only inverse/callback proofs and held original suffix2..5 packet."""
import copy
import json
import os
from pathlib import Path
import resource
import signal
import time

import e2b_next_TRAIN20_suffix_group_resume_20261008_v1 as group
import e2b_next_TRAIN20_suffix_collector_resume_20261008_v1 as worker
import e2b_next_TRAIN20_suffix_readout_resume_20261008_v1 as reader

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
read = lambda path: json.loads(Path(path).read_text())
ref = lambda path: {'path': str(Path(path).resolve()), 'sha256': group.sha(path)}


def write(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False); stream.write('\n')


def main():
    group.require(sorted(os.sched_getaffinity(0)) == [44] and os.environ.get('CUDA_VISIBLE_DEVICES') == '',
        'Source-only CPU44/emptyCUDA required')
    resource.setrlimit(resource.RLIMIT_AS, (128*2**20, 128*2**20)); signal.alarm(110); began = time.monotonic()
    authority = read(group.AUTHORITY)
    group.require(group.sha(group.AUTHORITY) == group.AUTHORITY_SHA, 'Actual earned report changed')
    oldfile = HERE/'e2b-next-TRAIN20-resume-20261008-preparation-v2.json'; old = read(oldfile)
    cpujob = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/e2b_next_TRAIN20_partial_source_overlay_CPU_resume_20261008_v2'
    cpu_receipt = read(cpujob/'receipt.json')
    cpu_plan = Path(cpu_receipt['command'][cpu_receipt['command'].index('--plan')+1])
    prefix = {'schema': 'e2b_TRAIN20_same_initial_policy_earned_prefix_v1', 'authority': ref(group.AUTHORITY),
        'CPU_authority': {'label': cpujob.name, 'receipt': ref(cpujob/'receipt.json'), 'launch': ref(cpujob/'launch.json'),
            'manifest': ref(cpujob/'job.json'), 'admitted_plan': ref(cpu_plan)},
        'logical_cycle_id': old['packet']['cycle_id'], 'common_policy': authority['common_policy'],
        'epochs': [{'epoch_id': group.AUTHORITY_SHA, 'authority': ref(group.AUTHORITY),
            'actor_identity': authority['actor_identity'], 'closed_owned_cleanup_verified': True, 'actual_GPU_failure_retained': True}],
        'records': [{**r, 'epoch_id': group.AUTHORITY_SHA} for r in authority['records']],
        'completed_indices': [0, 1], 'pending_indices': group.PENDING, 'pending_seeds': group.SEEDS[2:],
        'all6_qualified': False, 'optimizer_or_quality_qualified': False,
        'record_counting': 'Original earned0/1 stay under their actual actor epoch and count once; only2..5 may collect under a fresh same-policy owner.',
        'prior_attempt2_indeterminate_failure_retained': True}
    group.validate_prefix(prefix, verify_records=False); write(group.PREFIX, prefix)
    checks = ['exact_C0_CPU_report_route_and_earned_prefix_metadata']
    def check(name, condition):
        group.require(condition, name); checks.append(name)
    def reject(name, fn):
        try: fn()
        except ValueError: checks.append(name); return
        raise ValueError('Missing required rejection: '+name)
    check('original_multi_epoch_common_policy_excludes_only_process_owner',
        'actor_worker_pid' not in group.policy(authority['actor_identity']) and group.policy(authority['actor_identity']) == prefix['common_policy'])
    runtime = worker.prepared()
    namespace = runtime.main.__globals__
    check('original_private_thread_callback_preserved_and_only_target_guard_bound',
        namespace['_resume_bind_roles'] is worker.target_exit.bind_roles
        and namespace['_resume_check_thread'].__code__.co_filename != worker.target_exit.check_thread.__code__.co_filename)
    check('original_rich_collector_q_reset_image_callback_preserved',
        namespace['_offpolicy_collect'].__globals__['EPISODE'].name == 'e2b_next_TRAIN20_episode_resume_20261008_v2.py'
        and namespace['_offpolicy_collect'].__globals__['SUMMARY_INPUT_PROTOCOL'] == worker.original.image.projection.CONTRACT)
    calls = []
    def collect(index, identity, cycle_id):
        calls.append(index)
        return {'attempt_index': index, 'seed': group.SEEDS[index], 'actor_identity': identity, 'cycle_id': cycle_id,
            'task_id': group.TASK, 'snapshot_sha256': identity['snapshot_sha256'], 'reset_observed': True, 'tool_attempt': True,
            'reward': 0., 'reward_source': 'grader:SYNTHETIC_BINDING_FIXTURE_ONLY', 'policy_checkpoint': identity['policy_checkpoint'],
            'policy_version': identity['policy_version'], 'policy_base': identity['base_model'], 'policy_precision': identity['precision'],
            'base_checkpoint_sha256': identity['base_checkpoint_sha256'], 'rollout_id': 'CPU-FIXTURE-new-'+str(index),
            'environment_reset_id': 'CPU-FIXTURE-new-reset-'+str(index), 'segments': [{'input_ids': [1,2],
                'action_mask': [False,True], 'old_logprobs': [None,-1.], 'resum_segment_index': 0}],
            'density_calls': [{}], 'request_token_counts': [{'input_tokens': 1, 'output_tokens': 1}]}
    def forbidden(*args, **kwargs): raise ValueError('No learner/export/reload in source fixture')
    saved = worker.load_prefix; worker.load_prefix = lambda: prefix
    identity = {**authority['actor_identity'], 'actor_worker_pid': -123456789}
    args = {'collect_attempt': collect, 'identity': identity, 'cycle_id': prefix['logical_cycle_id'],
        'learn_export': forbidden, 'actor_reload': forbidden, 'fresh_learner_reload': forbidden}
    try:
        result = worker.collectors(**args)
        check('exactly_pending2_to5_once_and_original0_1_never_replayed', calls == group.PENDING and result['new_tool_attempts'] == 4
            and result['completed_indices_this_epoch'] == group.PENDING and result['optimizer_steps'] is None
            and result['learner_or_export_or_reload_or_restore_called'] is False)
        reject('archived_owner_impersonation_rejected', lambda: worker.collectors(**{**args,'identity':authority['actor_identity']}))
        reject('changed_policy_rejected', lambda: worker.collectors(**{**args,'identity':{**identity,'adapter_sha256':'0'*64}}))
        reject('changed_cycle_rejected', lambda: worker.collectors(**{**args,'cycle_id':'FOREIGN'}))
        reject('wrong_seed_rejected', lambda: group.geometry({**collect(2,identity,prefix['logical_cycle_id']),'seed':1},2,identity,prefix['logical_cycle_id']))
        reject('cross_epoch_record_rejected', lambda: group.geometry(collect(2,identity,prefix['logical_cycle_id']),2,authority['actor_identity'],prefix['logical_cycle_id']))
    finally: worker.load_prefix = saved
    metadata = worker.parent_value({})
    check('honest_multi_epoch_metadata_fullsix_wrapper_removed', metadata['planned_new_indices'] == group.PENDING
        and metadata['old_attempts_reused'] is True and metadata['old_attempts_recollected'] is False
        and metadata['one_actor_epoch_expected_for_all6'] is False and metadata['explicit_original_multi_epoch_resume'] is True)
    for name in ('learn','learner_phase','_learner_phase','reload_actor','_reload_actor'):
        reject('original_collector_only_'+name+'_forbidden', lambda name=name: getattr(runtime.Parent,name)(None))
    code, seams = reader.module_source(); reader.prepared()
    check('whole_original_readout_inverse_and_all_detailed_episode_gates_retained', len(seams) == 17
        and 'return original_episode(record,runtime,core)' in code and "steps.append(inherited.inherited.step_budget(record,runtime))" in code
        and "actual_task_coverage(directory)" in code and "semantic=scope['detailed'](job)" in code)
    packet = copy.deepcopy(old['packet'])
    files = [Path(__file__), Path(group.__file__), Path(worker.__file__), Path(reader.__file__), group.PREFIX, group.AUTHORITY,
        HERE/'e2b_next_TRAIN20_partial_readout_source_overlay_resume_20261008_v1.py', oldfile,
        Path(worker.target_exit.__file__), worker.target_exit.SOURCE,
        HERE/'e2b_next_TRAIN20_parent_session_target_exit_resume_20261008_test_v1.py',
        HERE/'e2b-next-TRAIN20-target-exit-guard-CPU-proof-resume-20261008-v1.json',
        *[Path(prefix['CPU_authority'][key]['path']) for key in ('receipt','launch','manifest','admitted_plan')]]
    sources = {**old['source_sha256'], **{str(path):group.sha(path) for path in files},
        **{r['record']['path']:r['record']['sha256'] for r in prefix['records']}}
    packet['source_sha256'] = sources
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    check('bounded_source_preparation_without_episode_or_array_reads', peak <= 128*2**20 and time.monotonic()-began <= 110)
    proof = HERE/'e2b-next-TRAIN20-suffix-CPU-proof-resume-20261008-v1.json'
    write(proof, {'schema':'e2b_TRAIN20_original_suffix_source_CPU_proof_v1','status':'PASS','checks':checks,'checks_passed':len(checks),
        'prefix_authority':ref(group.AUTHORITY),'actual_C0_CPU_receipt':ref(cpujob/'receipt.json'),
        'worker':ref(worker.__file__),'reader':ref(reader.__file__),'readout_membership_metadata_seams':seams,
        'original_episode_q_graph_grader_reset_image_thread_resource_guards_preserved':True,
        'target_exit_guard_proof':ref(HERE/'e2b-next-TRAIN20-target-exit-guard-CPU-proof-resume-20261008-v1.json'),
        'fixture_only_not_real_episode_or_reward':True,'episode_array_payloads_read_or_hashed':False,'GPU_HTTP_Docker_framework_calls':0,
        'CPU':{'affinity':[44],'math_threads':1,'peak_RSS_bytes':peak,'RLIMIT_AS_bytes':128*2**20,'wall_seconds':time.monotonic()-began,'worker_seconds':110,'outer_seconds':120}})
    sources[str(proof)] = group.sha(proof); packet['source_sha256'] = sources
    plan = copy.deepcopy(old)
    plan.update(schema='e2b_TRAIN20_suffix_original_preparation_v1',worker=str(Path(worker.__file__)),worker_sha256=group.sha(worker.__file__),
        packet=packet,source_sha256=sources,CPU_source_proof=ref(proof),prospective_reader=ref(reader.__file__),
        earned_prefix=ref(group.PREFIX),pending_indices=group.PENDING,planned_indices=group.PENDING,
        explicit_original_multi_epoch_resume=True,all6_new_actual_epoch_required=False,no_prior_records_as_new_group=False,
        decision='Collect only original TRAIN20 rich_3777 pending2..5 under a fresh same-initial-policy graph actor. Preserve earned0/1 bytes and prior failed receipts; same original seeds/reset/q/masks/grader/denominator6 and no learner/update. Require strict multi-epoch CPU readout before K6 collection claim.',
        worstcase_cost='Four original hard120s episodes=480s plus original startup/owned cleanup within parent1200/controller1290/queue1320. G0/5CPU/math2/64GiB/30000MiB added cap. No completed0/1 replay; no guaranteed grades/variance.',
        hold_reason='HELD for root source/resource/live-owner admission. Actual strict C0 earned0/1 bound; prospective verified-target-exit guard. No GPU/HTTP/Docker dispatch from preparation.')
    preparation = HERE/'e2b-next-TRAIN20-suffix-resume-20261008-preparation-v1.json'; write(preparation,plan)
    manifest = read(HERE/'e2b-next-TRAIN20-resume-20261008-manifest-preparation-v2.json')
    manifest.update(label='e2b_next_TRAIN20_suffix2_to5_collectors_resume_20261008_gpu0_v1',decision=plan['decision'],hold_reason=plan['hold_reason'],
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(Path(worker.__file__)),'--plan',
            str(HERE/'e2b-next-TRAIN20-suffix-resume-20261008-admitted-plan-v1.json'),'--output','{output}','--run'],
        source_sha256={**sources,str(preparation):group.sha(preparation)})
    manifest_file = HERE/'e2b-next-TRAIN20-suffix-resume-20261008-manifest-preparation-v1.json';write(manifest_file,manifest)
    cpu = {'schema':'e2b_TRAIN20_suffix_original_independent_readout_preparation_v1','dispatch_admitted':False,'default_off':True,
        'reader':str(Path(reader.__file__)),'reader_sha256':group.sha(reader.__file__),'CPU_source_proof':ref(proof),'operation':None,
        'earned_prefix':ref(group.PREFIX),'pending_indices':group.PENDING,'resources':{'CPU_threads':1,'math_threads':1,'host_RAM_GiB':2,
            'worker_seconds':110,'queue_seconds':150},'decision':'Run every original archived source/actual argv/resource/episode/q/graph/reset/image/cleanup gate on suffix2..5 and merge exactly earned0/1 once under original explicit multi-epoch contract. No optimizer or quality qualification.',
        'proposed_CPU_output':str(HERE/'e2b-next-TRAIN20-suffix-independent-readout-resume-20261008-result-v1.json'),
        'source_sha256':{**sources,str(preparation):group.sha(preparation),str(manifest_file):group.sha(manifest_file)},
        'hold_reason':'HELD until root binds exact actual suffix AP/MF/job/source admission; no prospective outcomes.'}
    write(HERE/'e2b-next-TRAIN20-suffix-readout-resume-20261008-preparation-v1.json',cpu)
    print(json.dumps({'status':'HELD_READY','proof':ref(proof),'prefix':ref(group.PREFIX),'preparation':ref(preparation),
        'manifest':ref(manifest_file),'sources':len(sources),'CPU_peak_RSS_bytes':peak}))


if __name__ == '__main__':
    main()
