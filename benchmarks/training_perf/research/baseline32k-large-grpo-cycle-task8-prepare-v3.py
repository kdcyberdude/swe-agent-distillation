"""Prepare the original next canonical TRAIN task without outcome selection."""
import ast
import hashlib
import importlib.util
import json
import os
import resource
import time
from pathlib import Path
from types import FunctionType

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREFIX = 'baseline32k-large-grpo-cycle-'
SELECTOR = HERE / 'grpo31_base_epoch_remaining_binder_TRAIN_prespec_resume_20261008.py'
SELECTOR_SHA = '436f982bbcdfe0b50eea1a5aea2beff37cc44db4bfa0cca1248412b531318319'


def link(path):
    path = Path(path).resolve()
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    return dict(path=str(path), sha256=digest)


def write(suffix, value):
    path = HERE / (PREFIX + suffix)
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
    return link(path)


def main():
    began = time.monotonic()
    assert os.sched_getaffinity(0) == {45} and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    assert link(SELECTOR)['sha256'] == SELECTOR_SHA
    spec = importlib.util.spec_from_file_location('baseline_original_TRAIN_selector', SELECTOR)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    namespace = dict(module.prescribe.__globals__, PREVIOUS_TASK=7)
    select = FunctionType(module.prescribe.__code__, namespace, module.prescribe.__name__,
                          module.prescribe.__defaults__, module.prescribe.__closure__)
    select.__kwdefaults__ = module.prescribe.__kwdefaults__
    value = select()
    assert value['task_number'] == 8 and value['instance_id'] == 'requests_7505'
    assert value['seeds'] == list(range(2026092900, 2026092906))
    assert value['objective']['combined_context_tokens'] == 32768 and value['objective']['retry_count'] == 0
    value.update(status='HELD_ORIGINAL_CANONICAL_TRAIN8_SOURCE_PREPARATION',
        selection_rule=value['selection_rule'].replace('task#5', 'task#7'),
        selection_trigger='Root-requested preparation of the next canonical TRAIN task. Original task7 incomplete-capture failures stay invalid for optimizer use; successful prefix and all failure costs remain retained. No automatic original campaign advance is claimed.',
        previous_task_number=7, original_selector_code_unchanged=True,
        original_selector=link(SELECTOR), preparation_source=link(__file__),
        task7_lineage=link(HERE / (PREFIX + 'task-lineage-v1.json')),
        complete_cycle_admission=False, current_learner_numerical_qualified=False,
        dispatch_admitted=False, default_off=True)
    selected = write('task8-selection-v3.json', value)
    reset_path = HERE / 'e2b-next-TRAIN8-snapshot-reset-evidence-resume-20261008-v1.json'
    reset = json.loads(reset_path.read_text())
    assert reset['status'] == 'EXACT_UPSTREAM_TREE_FRESH_RESET_PASS'
    assert reset['task_id'] == value['instance_id'] and reset['dataset_row']['base_commit'] == value['dataset_row']['base_commit']
    assert reset['reset']['snapshot_tree'] == reset['reset']['upstream_tree']
    assert reset['reset']['fresh_index_worktree_clean']
    assert link(reset['snapshot']['path']) == reset['snapshot']
    assert link(reset['primary_upstream']['path']) == reset['primary_upstream']
    assert link(reset['original_runner']['path']) == reset['original_runner']
    data = Path(value['dataset_row']['path']).read_bytes().splitlines(keepends=True)[value['dataset_row']['line_number'] - 1]
    assert hashlib.sha256(data).hexdigest() == value['dataset_row']['raw_line_sha256']
    assert hashlib.sha256(data).hexdigest() == reset['dataset_row']['raw_line_sha256']
    reused = write('task8-reset-reuse-v3.json', dict(
        status='UNCHANGED_PUBLISHED_SNAPSHOT_RESET_EVIDENCE_REUSED', task_number=8, task_id='requests_7505',
        original_reset_evidence=link(reset_path), snapshot=reset['snapshot'], primary_upstream=reset['primary_upstream'],
        original_runner=reset['original_runner'], actual_prior_reset=reset['reset'],
        current_snapshot_upstream_runner_and_dataset_row_hashes_match=True,
        dataset_row_hash_scopes=dict(selector='raw line including newline', reset='raw line including newline'),
        new_snapshot_extractions=0, new_Docker_GPU_or_actor_calls=0,
        scope='Published reset tree, snapshot bytes and unchanged task/grader source only. No large-model episode, policy or current lease evidence is inherited.'))
    collector = ROOT / 'grpo_workstation_lab/adapters/fresh_grounded_K6_group_entry_v1.py'
    parent = HERE / 'grpo31_genuine_supervisor_resume_20261008.py'
    collector_source, parent_source = collector.read_text(), parent.read_text()
    assert 'complete = all(result["status"] == "complete" for result in results)' in collector_source
    assert '"status": "complete_capture" if complete else "incomplete_capture"' in collector_source
    assert 'Original episode did not complete; retain failure' in parent_source
    assert '"retry_count": 0' in collector_source
    failure = write('original-failure-policy-v3.json', dict(
        status='ORIGINAL_SOURCE_RULES_OBSERVED', source_links=[link(collector), link(parent), link(SELECTOR)],
        complete_K6_requires_every_original_attempt_complete=True,
        timeout_keeps_failure_counted_and_creates_no_grader_reward=True,
        incomplete_capture_creates_no_prepared_group_or_optimizer_input=True,
        original_supervisor_stops_on_first_incomplete_episode=True,
        original_retry_count=0, original_automatic_failed_group_advancement=False,
        original_canonical_selector_reads_no_outcomes_and_accepts_PREVIOUS_TASK=True,
        prepared_task8_selection=selected, original_task7_failure_lineage=link(HERE / (PREFIX + 'task-lineage-v1.json')),
        current_task7_preparation_invalid_for_Adam=True, task7_optimizer_steps=0,
        task7_seed2_grader_reward=None, task7_seed2_complete_behavior_q=None,
        prior_successful_attempts_are_not_repeated_or_relabelled=True,
        next_task8_requires_new_actual_complete_group_and_original_audit=True))
    cost = write('task8-preparation-v3.json', dict(
        default_off=True, dispatch_allowed=False, root_authorized_canonical_preparation=True,
        task_selection=selected, reset_evidence_reuse=reused, original_failure_policy=failure,
        actor_collection_resources=dict(gpus=[2, 3, 4, 5], CPU_threads=21, RAM_GiB=144,
            queue_seconds=3600, service_seconds=3300, episode_seconds=1800, retries=0,
            max_steps=60, output_tokens_per_call=2048, context_cap=32768, planned_attempts=6),
        current_controllable_grader_probe=dict(prepared_source=str(HERE / (PREFIX + 'task8-grader-v1.py')),
            required_root_Docker_dispatch=True, CPU_affinity=[43], Docker_CPU_affinity=[43, 44],
            Docker_RAM_GiB=8, worker_seconds=180, external_seconds=200,
            decision='Verify original reference fix passes and unchanged baseline fails under accepted grader image before new large-model task8 collection.'),
        learner_integration=link(HERE / (PREFIX + 'PREP-v1.json')),
        missing=['Fresh task8 service/episode/collector source routes and current-boot root source/owner authority',
                 'Current accepted-image original reference/baseline grader control or compatible retained qualification',
                 'Actual complete K6 task8 outcomes and all original action/q/mask joins',
                 'Actual all-action learner audit then genuine Adam/export/reload/resume'],
        original_grader_rewards_unknown=True, cycles=0, optimizer_steps=0, MFU=None, physical_bandwidth=None,
        CPU=dict(affinity=[45], math_threads=1, seconds=time.monotonic() - began,
            peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            GPU_Docker_HTTP_framework_calls=0)))
    print(json.dumps(dict(selection=selected, reset_reuse=reused, failure_policy=failure, cost_preparation=cost)))


if __name__ == '__main__':
    main()
