"""Assemble verified earned exports once; no new rollout or GPU execution."""
import argparse
import os
from pathlib import Path
import resource
import signal
import sys
import time

prior = __import__('baseline32k-large-grpo-cycle-parent-close-v8')
HERE, ROOT, PREFIX = prior.HERE, prior.ROOT, prior.PREFIX
read, link, write = prior.read, prior.link, prior.write


def complete():
    began = time.monotonic()
    paths = [HERE / (PREFIX + f'CURRENT-attempt{i}-joined-v{4 if i < 3 else 6 if i < 5 else 8}.json')
        for i in range(6)]
    exports, bindings = [], []
    for path in paths:
        value = read(path)
        assert link(value['CPU_plan']['path']) == value['CPU_plan']
        plan = read(value['CPU_plan']['path'])
        admission = plan['root_source_admission']
        assert link(admission['path']) == admission
        review = read(admission['path'])
        assert review.get('source_review_passed', review.get('passed')) is True
        assert review['root_authorized_once'] is True
        assert link(value['observer_audit']['path']) == value['observer_audit']
        exports.append(value)
        bindings.append(dict(**link(path), source_admission=admission))
    stable = __import__('baseline32k-large-grpo-cycle-task8-stable_epoch-v2')
    handoff = __import__('baseline32k-large-grpo-cycle-task8-handoff-v1')
    namespace = handoff.prepared()
    prespec = read(stable.PRESPEC)
    original_records = link(ROOT / 'grpo_workstation_lab/adapters/resum_grpo_training_v1.py')
    assert original_records['sha256'] == namespace['SOURCE_PINS'][original_records['path']]
    spec = dict(maximum_completed_attempts=6, instance_id=prespec['instance_id'],
        policy={key: prespec['policy'][key] for key in ('version', 'alias', 'checkpoint')},
        base_checkpoint_sha256=prespec['policy']['base_checkpoint_sha256'],
        original_records_source=original_records, earned_export_prefix=bindings[:2])
    group = stable.assemble(exports, spec)
    group['export_bindings'] = bindings
    assert group['completed_attempts'] == 6 and group['pending_attempts'] == 0
    assert group['total_raw_agent_calls'] == 128 and group['total_raw_agent_actions'] == 93395
    assert [row['reward'] for row in group['episodes']] == [1, 0, 0, 0, 0, 1]
    records, summary = namespace['payloads'](spec, group)
    group_link = write(HERE / (PREFIX + 'complete-group-v1.json'), group)
    failed = read(prior.AUDIT)['failed_counter_observation']
    root_link = write(HERE / (PREFIX + 'complete-source-review-v1.json'), dict(
        source_review_passed=True, root_authorized_once=True, passed=True,
        actual_complete_group=group_link, producer=link(__file__),
        original_stable_epoch_source=link(stable.__file__), original_records_source=original_records,
        actual_export_bindings=bindings, original_attempt_indices=list(range(6)),
        actual_rewards=[1, 0, 0, 0, 0, 1], actual_epoch_count=group['actual_epoch_count'],
        original_stable_epoch_assembly_used=True, failed_counter_observation=failed,
        optimizer_admission=False, numerical_qualified=False, quality_admission=False,
        complete_cycle_qualified=False, continuous_whole_cycle_qualification=False))
    directory = HERE / (PREFIX + 'complete-handoff-v1')
    directory.mkdir(mode=0o700)
    records_link = write(directory / 'prepared_rollouts.json', records)
    contract = link(ROOT / 'grpo_workstation_lab/configs/evaluation_contract.json')
    direct = [link(__file__), link(prior.__file__), link(handoff.__file__),
        link(handoff.prior.__file__), link(handoff.prior.original.__file__),
        link(stable.__file__), link(stable.PRESPEC), contract, original_records, group_link, root_link]
    proof = dict(schema_version=1, kind='resum_grpo_training_preparation_v1',
        source_model_sha256=group['base_checkpoint_sha256'], output_sha256=records_link['sha256'],
        evaluation_contract_sha256=contract['sha256'], learner_compatible=True,
        bound_source_graph_verified_once=True, all_six_original_attempts_still_denominator=True,
        complete_group_binding=group_link, group_source_admission=root_link,
        direct_source_sha256={item['path']: item['sha256'] for item in direct})
    write(directory / 'prepared_provenance.json', proof)
    native = namespace['native_proof'](group, group_link, root_link, records_link['sha256'])
    namespace['verify_native_reuse'](native, proof, group, records_link['sha256'])
    write(directory / 'native_BASE_epoch_CURRENT_reuse.json', native)
    summary.update(prepared_rollouts=records_link, complete_group_binding=group_link,
        source_route_scope=namespace['task8_route_scope'], GPU_framework_calls=0,
        original_outer_GPU_completion_promoted=False, continuous_full_cycle_qualified=False,
        CPU_resources=dict(affinity=[46], wall_seconds=time.monotonic()-began,
            peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))
    result = write(directory / 'handoff_result.json', summary)
    assert not any(name in sys.modules for name in ('torch', 'numpy', 'vllm', 'transformers'))
    return dict(result=result, complete_group=group_link, prepared_rollouts=records_link,
        CPU_resources=summary['CPU_resources'], optimizer_steps=0, complete_cycles=0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    if not args.run:
        print('{"default_off":true,"GPU_framework_calls":0}')
    else:
        assert os.sched_getaffinity(0) == {46} and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
        resource.setrlimit(resource.RLIMIT_AS, (2 * 2**30, 2 * 2**30))
        signal.alarm(110)
        print(prior.json.dumps(complete()))
