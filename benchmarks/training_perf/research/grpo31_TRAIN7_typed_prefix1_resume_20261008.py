"""Original stable assembly of one earned task7 CURRENT export; default off."""
import argparse
import hashlib
import json
import resource
from pathlib import Path

import grpo31_TRAIN7_stable_epoch_resume_20261008 as stable

HERE = Path(__file__).resolve().parent
PREFIX = 'grpo31-TRAIN7-independent-epoch0-resume-20261008'
PREPARATION = HERE / (PREFIX + '-typed-prefix1-preparation-v1.json')
ACTUAL = HERE / (PREFIX + '-typed-prefix1-admitted-plan-v1.json')
JOIN = HERE / (PREFIX + '-readout-join-attempt0-result-v1.json')
JOIN_PLAN = HERE / (PREFIX + '-readout-join-attempt0-admitted-plan-v5.json')


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def link(path):
    return dict(path=str(Path(path).resolve()), sha256=sha(path))


def write(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
    return link(path)


def prepare():
    # Parent reports the genuine join completion before this metadata-only route.
    cpu = json.loads(JOIN_PLAN.read_text())
    prespec = json.loads(stable.PRESPEC.read_text())
    export = dict(**link(JOIN), actual_CPU_plan=link(JOIN_PLAN),
        source_admission=cpu['root_source_admission'])
    sources = dict(cpu['source_sha256'])
    for path in (JOIN, JOIN_PLAN, Path(__file__).resolve(), Path(stable.__file__).resolve(),
        stable.PRESPEC, HERE / 'grpo31_TRAIN7_routes_resume_20261008.py',
        HERE / 'grpo31_base_epoch_remaining_binder_TRAIN_stable_epoch_resume_20261008.py',
        stable.ORIGINAL):
        sources[str(path)] = sha(path)
    value = dict(schema='grpo31_TRAIN7_original_typed_prefix1_preparation_v1',
        default_off=True, dispatch_admitted=False, root_authorized_once=False,
        instance_id=prespec['instance_id'],
        policy={key: prespec['policy'][key] for key in ('version', 'alias', 'checkpoint')},
        base_checkpoint_sha256=prespec['policy']['base_checkpoint_sha256'],
        maximum_completed_attempts=1, planned_rollouts=6,
        original_records_source=link(HERE.parents[2] / 'grpo_workstation_lab/adapters/resum_grpo_training_v1.py'),
        assembly_source=link(Path(stable.__file__).resolve()),
        root_source_admission=cpu['root_source_admission'], exports=[export],
        source_sha256=dict(sorted(sources.items())),
        resources=dict(CPU=45, math_threads=1, max_RAM_bytes=2 * 1024**3,
            root_actual_RSS_allocation_bytes=650 * 1024**2, worker_seconds=110,
            external_seconds=120, GPU_calls=0, HTTP_calls=0),
        command=['/usr/bin/python3', str(Path(__file__).resolve()), '--run', '--plan',
            str(ACTUAL), '--output', str(HERE / (PREFIX + '-typed-prefix1-result-v1.json'))],
        original_denominator_rewards_owners_density_unchanged=True,
        optimizer_admission=False, quality_admission=False)
    return write(PREPARATION, value)


def run(plan_path, output):
    resource.setrlimit(resource.RLIMIT_AS, (2 * 1024**3, 2 * 1024**3))
    if plan_path != ACTUAL:
        raise ValueError('Exact appended original-prefix CPU plan required')
    plan = json.loads(plan_path.read_text()); held = json.loads(PREPARATION.read_text())
    flags = {'default_off': False, 'dispatch_admitted': True, 'root_authorized_once': True}
    if any(plan.get(key) is not value for key, value in flags.items()):
        raise ValueError('Parent admission required for actual original assembly')
    if {key: value for key, value in plan.items() if key not in flags} != {
        key: value for key, value in held.items() if key not in flags}:
        raise ValueError('Every protected typed-prefix field and source must remain exact')
    for path, expected in plan['source_sha256'].items():
        if sha(path) != expected:
            raise ValueError('Original actual CURRENT/source closure changed: ' + path)
    export = json.loads(JOIN.read_text())
    group = stable.assemble([export], plan)
    if not (group['schema'] == stable.KIND and group['completed_attempts'] == 1
        and group['pending_attempts'] == 5 and group['records'] is None
        and group['optimizer_admission'] is False):
        raise ValueError('Only original earned partial K6 assembly is admitted')
    group.update(export_bindings=plan['exports'], plan_sha256=sha(plan_path),
        original_root_source_authority=plan['root_source_admission'],
        actual_CPU_affinity=sorted(__import__('os').sched_getaffinity(0)))
    return write(output, group)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', action='store_true'); parser.add_argument('--run', action='store_true')
    parser.add_argument('--plan', type=Path); parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.prepare:
        print(json.dumps(prepare())); return
    if args.run:
        if args.plan is None or args.output is None:
            raise ValueError('Exact original-prefix plan and append-only output required')
        print(json.dumps(run(args.plan.resolve(), args.output.resolve()))); return
    print('DEFAULT_OFF')


if __name__ == '__main__':
    main()
