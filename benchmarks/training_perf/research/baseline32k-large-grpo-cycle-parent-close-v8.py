"""CPU-only original seed5 readout and earned complete-K6 learner handoff."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREFIX = 'baseline32k-large-grpo-cycle-parent-'
JOB = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-large-grpo-TRAIN8-collection-v8'
READER = HERE / (PREFIX + 'readout-v8.py')
AUDIT = HERE / (PREFIX + 'observer-audit-v8.json')
REVIEW = HERE / (PREFIX + 'readout-root-review-v8.json')


def read(path):
    return json.loads(Path(path).read_text())


def link(path):
    path = Path(path).resolve()
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    return dict(path=str(path), sha256=digest)


def write(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')
    return link(path)


def admitted(mode, **additions):
    prep_path = HERE / (PREFIX + 'readout-' + mode + '-PREP-v8.json')
    prep = read(prep_path)
    job = read(JOB / 'job.json')
    outer = read(job['command'][job['command'].index('--plan') + 1])
    spec = dict(prep, default_off=False, dispatch_admitted=True,
        root_source_admission=link(REVIEW), GPU_manifest=link(JOB / 'job.json'),
        GPU_admitted_plan=outer['original_collector_admitted_plan'], **additions)
    descriptors = [spec[key] for key in ('root_source_admission', 'GPU_manifest', 'GPU_admitted_plan')]
    if mode != 'audit':
        descriptors.append(spec['observer_audit'])
    descriptors.extend(spec.get('CURRENT_chunks', []))
    spec['source_sha256'] = {**prep['source_sha256'], str(prep_path): link(prep_path)['sha256'],
        **{item['path']: item['sha256'] for item in descriptors}}
    module = __import__('baseline32k-large-grpo-cycle-parent-readout-v8')
    path = module.admitted_path(spec, mode)
    write(path, spec)
    module.admission(spec, path, mode, 2)
    return path


def execute(mode, output, **additions):
    plan = admitted(mode, **additions)
    log = output.with_suffix('.log')
    with log.open('x') as stream:
        subprocess.run(['/usr/bin/python3', str(READER), '--run', '--mode', mode,
            '--epoch', '2', '--plan', str(plan), '--output', str(output)],
            stdout=stream, stderr=subprocess.STDOUT, check=True, timeout=120)
    return link(output)


def audit():
    module = __import__('baseline32k-large-grpo-cycle-parent-readout-v8')
    assert module.failed_observer_gate()
    sources = {}
    for mode in ('audit', 'chunk', 'join'):
        path = HERE / (PREFIX + 'readout-' + mode + '-PREP-v8.json')
        for name, digest in read(path)['source_sha256'].items():
            assert name not in sources or sources[name] == digest
            sources[name] = digest
        sources[str(path)] = link(path)['sha256']
    for name, digest in sources.items():
        assert link(name)['sha256'] == digest, 'Actual frozen readout source changed: ' + name
    write(REVIEW, dict(source_review_passed=True, root_authorized_once=True, blockers=[],
        checked_at_UTC=datetime.now(timezone.utc).isoformat(), reviewed_source_sha256=sources,
        producer=link(__file__), CPU_affinity=[46], actual_parent_receipt=link(JOB / 'receipt.json'),
        failure_scope=module.observer_scope(), decision='Original earned seed5 readout only; '
        'actual queue exit1 and GPU2 measurement failure remain visible. Original owner, '
        'source, rewards, native CURRENT and action/q correspondence gates remain unchanged.',
        optimizer_admission=False, complete_cycle_qualified=False, numerical_qualified=False,
        pilot_training_quality_qualified=False, broader_quality_qualified=False))
    return execute('audit', AUDIT)


def remaining():
    evidence = read(AUDIT)
    episode = next(row for row in evidence['episodes'] if row['attempt_index'] == 5)
    assert episode['calls'] == 60 and episode['actions'] == 28209
    chunks = [execute('chunk', HERE / (PREFIX + f'CURRENT-attempt5-calls{start}-v8.json'),
        observer_audit=link(AUDIT), attempt_index=5, call_start=start, call_count=min(8, 60-start))
        for start in range(0, 60, 8)]
    joined = execute('join', HERE / (PREFIX + 'CURRENT-attempt5-joined-v8.json'),
        observer_audit=link(AUDIT), attempt_index=5, CURRENT_chunks=chunks)
    exports = [read(HERE / (PREFIX + f'CURRENT-attempt{i}-joined-v{4 if i < 3 else 6}.json'))
        for i in range(5)] + [read(joined['path'])]
    stable = __import__('baseline32k-large-grpo-cycle-task8-stable_epoch-v2')
    prespec = read(stable.PRESPEC)
    spec = dict(maximum_completed_attempts=6, instance_id=prespec['instance_id'],
        policy={key: prespec['policy'][key] for key in ('version', 'alias', 'checkpoint')},
        base_checkpoint_sha256=prespec['policy']['base_checkpoint_sha256'])
    group = stable.assemble(exports, spec)
    assert group['completed_attempts'] == 6 and group['pending_attempts'] == 0
    assert group['total_raw_agent_calls'] == 128 and group['total_raw_agent_actions'] == 93395
    assert [row['reward'] for row in group['episodes']] == [1, 0, 0, 0, 0, 1]
    group_link = write(HERE / (PREFIX + 'complete-group-v1.json'), group)
    root_link = write(HERE / (PREFIX + 'complete-source-review-v1.json'), dict(
        source_review_passed=True, root_authorized_once=True, passed=True,
        actual_complete_group=group_link, producer=link(__file__), original_stable_epoch_source=link(stable.__file__),
        original_attempt_indices=list(range(6)), actual_rewards=[1, 0, 0, 0, 0, 1],
        actual_epoch_count=group['actual_epoch_count'], original_stable_epoch_assembly_used=True,
        failed_counter_observation=evidence['failed_counter_observation'],
        optimizer_admission=False, numerical_qualified=False, quality_admission=False,
        complete_cycle_qualified=False, continuous_whole_cycle_qualification=False))
    handoff = __import__('baseline32k-large-grpo-cycle-task8-handoff-v1')
    namespace = handoff.prepared()
    records, summary = namespace['payloads'](dict(spec,
        earned_export_prefix=group['export_bindings'][:2]), group)
    directory = HERE / (PREFIX + 'complete-handoff-v1')
    directory.mkdir(mode=0o700)
    records_link = write(directory / 'prepared_rollouts.json', records)
    contract = ROOT / 'grpo_workstation_lab/configs/evaluation_contract.json'
    proof = dict(schema_version=1, kind='resum_grpo_training_preparation_v1',
        source_model_sha256=group['base_checkpoint_sha256'], output_sha256=records_link['sha256'],
        evaluation_contract_sha256=link(contract)['sha256'], learner_compatible=True,
        bound_source_graph_verified_once=True, all_six_original_attempts_still_denominator=True,
        complete_group_binding=group_link, group_source_admission=root_link,
        direct_source_sha256={item['path']: item['sha256'] for item in [
            link(__file__), link(handoff.__file__), link(namespace['original'].__file__),
            link(stable.__file__), link(stable.PRESPEC), link(contract), group_link, root_link]})
    write(directory / 'prepared_provenance.json', proof)
    native = namespace['native_proof'](group, group_link, root_link, records_link['sha256'])
    namespace['verify_native_reuse'](native, proof, group, records_link['sha256'])
    write(directory / 'native_BASE_epoch_CURRENT_reuse.json', native)
    summary.update(prepared_rollouts=records_link, complete_group_binding=group_link,
        source_route_scope=namespace['task8_route_scope'], GPU_framework_calls=0,
        original_outer_GPU_completion_promoted=False, continuous_full_cycle_qualified=False)
    write(directory / 'handoff_result.json', summary)
    return dict(complete_group=group_link, prepared_rollouts=records_link,
        handoff_directory=str(directory), optimizer_steps=0, complete_cycles=0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['audit', 'remaining'])
    args = parser.parse_args()
    if args.mode is None:
        print('{"default_off":true,"GPU_framework_calls":0}')
    else:
        assert os.sched_getaffinity(0) == {46} and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
        resource.setrlimit(resource.RLIMIT_AS, (2 * 2**30, 2 * 2**30))
        signal.alarm(120 if args.mode == 'audit' else 1200)
        began = time.monotonic()
        print(json.dumps(dict(result=audit() if args.mode == 'audit' else remaining(),
            wall_seconds=time.monotonic()-began, GPU_framework_calls=0)))
