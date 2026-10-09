"""Held original epoch2 from actual prefix2; no GPU, model or data scans."""
import argparse
import copy
import hashlib
import json
import os
import resource
import time
from pathlib import Path

import grpo31_TRAIN7_supervisor_v2_resume_20261008 as worker
import grpo31_TRAIN7_readout_v4_resume_20261008 as reader

HERE = Path(__file__).resolve().parent
OLD = worker.names(1)
PREFIX = worker.names(2)
GROUP = HERE / (OLD + '-typed-prefix2-result-v1.json')
GROUP_PLAN = HERE / (OLD + '-typed-prefix2-admitted-plan-v1.json')
GROUP_HELD = HERE / (OLD + '-typed-prefix2-preparation-v1.json')
GROUP_JOB = HERE.parents[2] / 'benchmarks/results/training_perf/gpu_queue/jobs/grpo31_TRAIN7_fastapi13786_epoch1_CPU_typed_prefix2_resume_20261008_v1'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def link(path):
    return {'path': str(Path(path).resolve()), 'sha256': sha(path)}


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
    return link(path)


def renamed(value, old, new):
    if isinstance(value, str):
        return value.replace(old, new).replace(old.lower(), new.lower())
    if isinstance(value, list):
        return [renamed(item, old, new) for item in value]
    if isinstance(value, dict):
        return {renamed(key, old, new): renamed(item, old, new) for key, item in value.items()}
    return value


def prepare():
    began = time.monotonic()
    if list(os.sched_getaffinity(0)) != [45] or os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('Root allocated bounded source-preparation CPU45')
    job, receipt, launch = (read(GROUP_JOB / name) for name in ('job.json', 'receipt.json', 'launch.json'))
    actual, held = read(GROUP_PLAN), read(GROUP_HELD)
    flags = {'default_off': False, 'dispatch_admitted': True, 'root_authorized_once': True}
    if not (actual == dict(held, **flags) and receipt['exit_code'] == 0 and not receipt['timed_out']
            and receipt['reason'] == 'completed' and job['gpus'] == []
            and job['dispatch_allowed'] is True and job['default_off'] is False
            and job['source_sha256'][str(GROUP_PLAN)] == sha(GROUP_PLAN)
            and launch['source_sha256'] == job['source_sha256']
            and receipt['command'] == launch['command'] == job['command']):
        raise ValueError('Only actual root-earned prefix2 CLOSED0 admits preparation')
    plan = read(HERE / (OLD + '-preparation-v2.json'))
    sources = {**plan['source_sha256'], **read(HERE / (OLD + '-admitted-plan-v3.json'))['source_sha256'],
        **held['source_sha256']}
    templates = {}
    inverse = {}
    for role, old_id, new_id in [('acting', 'RESUMHEADPP1TRAIN7FASTAPI13786E1OCT08A', 'RESUMHEADPP1TRAIN7FASTAPI13786E2OCT08A'),
            ('summary', 'RESUMFROZENTRAIN7FASTAPI13786E1OCT08A', 'RESUMFROZENTRAIN7FASTAPI13786E2OCT08A')]:
        original = read(plan['service_templates'][role]['path'])
        value = renamed(original, old_id, new_id)
        if renamed(value, new_id, old_id) != original:
            raise ValueError('Only fresh service identity paths may change')
        if Path(value['resource_request']['artifact_root']).exists() or Path(value['private_TMP']).exists():
            raise ValueError('Fresh epoch2 service artifacts and TMP required')
        if not (value['root_authorized_once'] is False and value['policy_version'] == 'base'
                and value['resource_request']['timeout_seconds'] == 3300
                and value['resource_request']['timeout_stop_seconds'] == 30):
            raise ValueError('Original immutable BASE service and lifetime contract')
        templates[role] = write(HERE / (PREFIX + '-' + role + '-held-service-template-v1.json'), value)
        sources[templates[role]['path']] = templates[role]['sha256']
        inverse[role] = {'only_service_identity_changed': True, 'original_template': plan['service_templates'][role],
            'fresh_template': templates[role], 'model_source_and_header_witness_reused': True,
            'actual_runtime_build_equality_required': True}
    prior = dict(**link(GROUP), source_admission=link(GROUP_PLAN))
    plan.update(epoch_index=2, bounded_attempt_index=2, initial_completed_attempts=2,
        pending_attempt_indices=[2, 3, 4, 5], prior_partial_group=prior, default_off=True, dispatch_admitted=False,
        service_templates=templates, episode_id='GRPO31TRAIN7FASTAPI13786E2OCT08A',
        command=['/usr/bin/python3', str(Path(worker.__file__).resolve()), '--run', '--plan',
            str(HERE / (PREFIX + '-admitted-plan-v3.json')), '--output', '{output}'],
        prospective_readouts={mode: str(HERE / (PREFIX + '-readout-' + mode + '-preparation-v4.json'))
            for mode in ('audit', 'chunk', 'join')})
    plan.pop('CPU_proof', None)
    gate = worker.prescribed_gate(plan)
    if gate['completed_attempts_before_epoch'] != 2 or gate['pending_attempt_indices'] != [2, 3, 4, 5]:
        raise ValueError('Only earned attempts0/1 and original pending seeds2..5')
    negatives = []
    for change in ({'bounded_attempt_index': 1}, {'initial_completed_attempts': 1}, {'pending_attempt_indices': [1, 2, 3, 4, 5]}):
        candidate = dict(plan, **change)
        try:
            worker.prescribed_gate(candidate)
        except ValueError as exc:
            negatives.append(str(exc))
        else:
            raise ValueError('Original pending-prefix guard must reject duplication')
    worker.prepared(2)
    proof = write(HERE / (PREFIX + '-CPU-source-proof-v1.json'),
        dict(schema='grpo31_TRAIN7_original_epoch2_source_proof_v1', status='PASS',
            proof_source=link(Path(__file__).resolve()), actual_typed_prefix_CLOSED0=link(GROUP_JOB / 'receipt.json'),
            actual_typed_prefix_CPU_plan=link(GROUP_PLAN), earned_prefix=prior, original_prefix_gate=gate,
            wrong_pending_suffix_negatives=negatives, exact_fresh_template_identity_inverses=inverse,
            original_epoch2_worker_namespace_compile_positive=True,
            original_worker_readout_arithmetic_limits_owners_cleanup_unchanged=True,
            runtime_prefix_and_full_service_build_gates_still_required=True,
            original2340s_insufficient_lifetime_cutoff_preserved=True,
            GPU_HTTP_Docker_model_data_scans=0))
    for item in [link(GROUP), link(GROUP_PLAN), link(GROUP_HELD), proof, link(Path(__file__).resolve()),
            link(HERE / (OLD + '-admitted-plan-v3.json')), link(HERE / (OLD + '-manifest-v2.json'))]:
        sources[item['path']] = item['sha256']
    plan.update(CPU_proof=proof, source_sha256=dict(sorted(sources.items())))
    prep = write(HERE / (PREFIX + '-preparation-v2.json'), plan)
    mf = read(HERE / (OLD + '-manifest-preparation-v2.json'))
    mf.update(label='grpo31_TRAIN7_fastapi13786_epoch2_resume_20261008_v2', command=plan['command'],
        source_sha256={**plan['source_sha256'], prep['path']: prep['sha256']},
        default_off=True, dispatch_admitted=False)
    manifest = write(HERE / (PREFIX + '-manifest-preparation-v2.json'), mf)
    cpus = {}
    for mode in ('audit', 'chunk', 'join'):
        cpu = read(HERE / (OLD + '-readout-' + mode + '-preparation-v4.json'))
        cpu.update(epoch_index=2, CPU_proof=proof,
            GPU_exact_manifest_path=str(HERE / (PREFIX + '-manifest-v2.json')),
            GPU_exact_admitted_plan_path=str(HERE / (PREFIX + '-admitted-plan-v3.json')),
            source_sha256={**plan['source_sha256'], prep['path']: prep['sha256'], manifest['path']: manifest['sha256']},
            command=['/usr/bin/python3', str(Path(reader.__file__).resolve()), '--run', '--mode', mode,
                '--epoch', '2', '--plan', '{root_earned_exact_admitted_plan}', '--output', '{root_append_only_actual_output}'])
        cpus[mode] = write(HERE / (PREFIX + '-readout-' + mode + '-preparation-v4.json'), cpu)
    guide = write(HERE / (PREFIX + '-CPU-latebinding-preparation-v1.json'),
        dict(schema='grpo31_TRAIN7_epoch2_CPU_latebinding_preparation_v1', default_off=True,
            dispatch_admitted=False, root_authorized_once=False, GPU_preparation=prep,
            GPU_manifest_preparation=manifest, CPU_preparations=cpus, CPU_source_proof=proof,
            missing_root_GPU_admission_and_actual_GPU_CLOSED0=True,
            actual_GPU_plan_path=str(HERE / (PREFIX + '-admitted-plan-v3.json')),
            actual_GPU_manifest_path=str(HERE / (PREFIX + '-manifest-v2.json')),
            original_GPU_manifest_metadata_flags_must_remain_held_true_false=True,
            original_prepared_root_authorized_once_true_is_a_runtime_required_sentinel_not_dispatch_authority=True,
            actual_root_dispatch_allowed_and_source_admission_still_required=True,
            prefix_and_pending={'earned': [0, 1], 'pending': [2, 3, 4, 5], 'original_denominator': 6},
            original_CPU_worker_seconds=110, original_CPU_external_seconds=120,
            original_CPU_AS_and_RSS_bytes=2 * 2**30,
            actual_observer_and_chunk_hashes_pending_until_genuine_completion=True,
            optimizer_admission=False, K6_admission=False, quality_admission=False,
            CPU_resources=dict(affinity=sorted(os.sched_getaffinity(0)), math_threads=1,
                wall_seconds=time.monotonic() - began,
                peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                address_space_limit_bytes=resource.getrlimit(resource.RLIMIT_AS)[0],
                GPU_HTTP_Docker_model_data_scans=0)))
    print(json.dumps({'GPU_preparation': prep, 'GPU_manifest_preparation': manifest,
        'CPU_preparations': cpus, 'CPU_source_proof': proof, 'CPU_latebinding_guide': guide}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', action='store_true')
    args = parser.parse_args()
    if args.prepare:
        prepare()
    else:
        print('DEFAULT_OFF')
