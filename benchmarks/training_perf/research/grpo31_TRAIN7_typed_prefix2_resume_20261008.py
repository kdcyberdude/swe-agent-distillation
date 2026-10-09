"""Held assembly of exactly two earned original CURRENT exports; no dispatch."""
import argparse
import hashlib
import json
import os
import resource
import signal
import sys
import time
from pathlib import Path

import grpo31_TRAIN7_stable_epoch_resume_20261008 as stable

HERE = Path(__file__).resolve().parent
PREFIX = 'grpo31-TRAIN7-independent-epoch1-resume-20261008'
PREPARATION = HERE / (PREFIX + '-typed-prefix2-preparation-v1.json')
ACTUAL = HERE / (PREFIX + '-typed-prefix2-admitted-plan-v1.json')
JOIN_STEMS = ['grpo31-TRAIN7-independent-epoch0-resume-20261008-readout-join-attempt0',
    PREFIX + '-readout-join-attempt1']


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def link(path):
    return {'path': str(Path(path).resolve()), 'sha256': sha(path)}


def write(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
    return link(path)


def prepare():
    # Root invokes this only after both genuine strict CURRENT joins close.
    sources = {}
    exports = []
    for index, stem in enumerate(JOIN_STEMS):
        join = HERE / (stem + '-result-v1.json')
        cpu_path = HERE / (stem + '-admitted-plan-v5.json')
        cpu = json.loads(cpu_path.read_text())
        if not (cpu['default_off'] is False and cpu['dispatch_admitted'] is True
                and cpu['attempt_index'] == index):
            raise ValueError('Each original join needs its exact root CPU admission')
        exports.append(dict(**link(join), actual_CPU_plan=link(cpu_path),
            source_admission=cpu['root_source_admission']))
        for path, digest in cpu['source_sha256'].items():
            if path in sources and sources[path] != digest:
                raise ValueError('Original CURRENT closures disagree')
            sources[path] = digest
        sources[str(join)] = sha(join)
        sources[str(cpu_path)] = sha(cpu_path)
    for path in (Path(__file__).resolve(), Path(stable.__file__).resolve(), stable.PRESPEC,
            HERE / 'grpo31_TRAIN7_routes_resume_20261008.py',
            HERE / 'grpo31_base_epoch_remaining_binder_TRAIN_stable_epoch_resume_20261008.py', stable.ORIGINAL):
        sources[str(path)] = sha(path)
    prespec = json.loads(stable.PRESPEC.read_text())
    value = dict(schema='grpo31_TRAIN7_original_typed_prefix2_preparation_v1',
        default_off=True, dispatch_admitted=False, root_authorized_once=False,
        instance_id=prespec['instance_id'],
        policy={key: prespec['policy'][key] for key in ('version', 'alias', 'checkpoint')},
        base_checkpoint_sha256=prespec['policy']['base_checkpoint_sha256'],
        maximum_completed_attempts=2, planned_rollouts=6,
        original_records_source=link(HERE.parents[2] / 'grpo_workstation_lab/adapters/resum_grpo_training_v1.py'),
        assembly_source=link(Path(stable.__file__).resolve()), exports=exports,
        root_source_admissions=[item['source_admission'] for item in exports],
        source_sha256=dict(sorted(sources.items())),
        resources=dict(CPU=45, math_threads=1, max_RAM_bytes=2 * 1024**3,
            root_actual_RSS_allocation_bytes=1280 * 1024**2, worker_seconds=110,
            external_seconds=120, GPU_HTTP_framework_calls=0),
        original_denominator_rewards_owners_density_unchanged=True,
        optimizer_admission=False, K6_admission=False, quality_admission=False)
    return write(PREPARATION, value)


def run(plan_path, output):
    began = time.monotonic()
    resource.setrlimit(resource.RLIMIT_AS, (2 * 1024**3, 2 * 1024**3))
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Original CPU110s cap')))
    signal.alarm(110)
    if plan_path != ACTUAL or output != HERE / (PREFIX + '-typed-prefix2-result-v1.json'):
        raise ValueError('Exact appended original-prefix CPU routes required')
    if not (1 <= len(os.sched_getaffinity(0)) <= 2 and os.environ.get('CUDA_VISIBLE_DEVICES') == ''):
        raise ValueError('Root bounded CPU-only allocation required')
    plan = json.loads(plan_path.read_text())
    held = json.loads(PREPARATION.read_text())
    flags = {'default_off': False, 'dispatch_admitted': True, 'root_authorized_once': True}
    if any(plan.get(key) is not value for key, value in flags.items()):
        raise ValueError('Root original-prefix admission required')
    if {key: value for key, value in plan.items() if key not in flags} != {
            key: value for key, value in held.items() if key not in flags}:
        raise ValueError('Every protected typed-prefix field and source remains exact')
    for path, expected in plan['source_sha256'].items():
        if sha(path) != expected:
            raise ValueError('Original actual CURRENT/source closure changed: ' + path)
    exports = [json.loads(Path(item['path']).read_text()) for item in plan['exports']]
    group = stable.assemble(exports, plan)
    if not (group['schema'] == stable.KIND and group['completed_attempts'] == 2
            and group['pending_attempts'] == 4 and group['records'] is None
            and group['optimizer_admission'] is False):
        raise ValueError('Only the two earned original attempts are admitted')
    if any(name in sys.modules for name in ('torch', 'numpy', 'vllm', 'transformers', 'triton')):
        raise ValueError('Original assembly stays stdlib-only')
    group.update(export_bindings=plan['exports'], plan_sha256=sha(plan_path),
        original_root_source_authorities=plan['root_source_admissions'],
        CPU_resources=dict(affinity=sorted(os.sched_getaffinity(0)),
            wall_seconds=time.monotonic() - began,
            peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            GPU_HTTP_framework_calls=0))
    if group['CPU_resources']['peak_RSS_bytes'] > plan['resources']['root_actual_RSS_allocation_bytes']:
        raise ValueError('Root original-prefix RSS allocation exceeded')
    return write(output, group)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.prepare:
        print(json.dumps(prepare()))
    elif args.run:
        if args.plan is None or args.output is None:
            raise ValueError('Exact admitted CPU plan and append-only output required')
        print(json.dumps(run(args.plan.resolve(), args.output.resolve())))
    else:
        print('DEFAULT_OFF')
