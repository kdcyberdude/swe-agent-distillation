"""Default-off fresh seed5B metadata for the bounded original launch identity retry."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import resource

import grpo31_base_epoch_remaining_binder_seed5_supervisor_v5_resume_20261008 as worker
import grpo31_base_epoch_remaining_binder_seed5_readout_v7_resume_20261008 as reader

HERE = Path(__file__).resolve().parent
PREFIX = 'grpo31-base-epoch-group-seed5-resume-20261008'


def descriptor(path):
    path = Path(path).resolve()
    with path.open('rb') as stream: digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    return {'path': str(path), 'sha256': digest}


def save(path, value):
    with path.open('x') as stream: stream.write(json.dumps(value, indent=2, allow_nan=False) + '\n')
    return descriptor(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--prepare', action='store_true'); args = parser.parse_args()
    if not args.prepare:
        print('{"status":"DEFAULT_OFF","GPU_calls":0,"future_outcome_reads":0}'); return
    resource.setrlimit(resource.RLIMIT_AS, (2 * 1024**3, 2 * 1024**3))
    old_paths = [HERE / (PREFIX + '-' + suffix + '.json') for suffix in ('preparation-v4', 'manifest-preparation-v4', 'readout-preparation-v6')]
    expected = ['9c8d15a63ce728f60ec56ccc92732b7ec482bdeb51316883d9a07b9c8d8e6f4a',
        '18a824e511532e33c07211a7616e3fcffbd35c162c6c0f625edb21b820e8e24d',
        '120afeb846497c939ed6461797450a6055137c99036e981a167928492943bc39']
    if [descriptor(path)['sha256'] for path in old_paths] != expected: raise ValueError('Exact frozen prior seed5 packet required')
    gpu, manifest, cpu = [json.loads(path.read_text()) for path in old_paths]
    runtime = worker.prepared(5); templates = {}; additional = {}
    for name, role, identity in (('acting', 'actor', 'RESUMHEADPP1OCT08SEED5B'), ('summary', 'compactor', 'RESUMFROZENOCT08SEED5B')):
        old = json.loads(Path(gpu['service_templates'][name]['path']).read_text())
        template = runtime['service'].build(role, identity, old['resource_request']['ports'][0], False)
        if Path(template['resource_request']['artifact_root']).exists() or Path(template['private_TMP']).exists():
            raise ValueError('Fresh unique service artifact/TMP required')
        value = save(HERE / (PREFIX + '-' + name + '-service-template-held-v3.json'), template)
        templates[name] = value; additional[value['path']] = value['sha256']
    failed = HERE.parents[2] / 'benchmarks/results/training_perf/gpu_queue/jobs/grpo31_BASE_epoch_seed5_resume_20261008_v5/worker/result.json'
    failure = json.loads(failed.read_text())
    if failure['completed'] is not False or failure['episode_directory'] is not None:
        raise ValueError('Retain original failed startup with no attempted native episode')
    proof = HERE / 'grpo31-base-remaining-seed5-known-identity-resume-20261008-CPU-proof-v1.json'
    proof_source = HERE / 'grpo31_base_epoch_remaining_binder_seed5_identity_CPU_proof_resume_20261008.py'
    paths = [*old_paths, Path(worker.__file__), Path(reader.__file__), proof, proof_source, failed, Path(__file__),
        HERE / 'grpo31-base-remaining-seed5-owned-release-resume-20261008-result-v1.json']
    for path in paths:
        value = descriptor(path); additional[value['path']] = value['sha256']
    source = {**gpu['source_sha256'], **additional}
    policy = {'scope': 'Only exact returned-invocation owner capture may retry original p.identity through initial launch/exec transition.',
        'deadline': 'min(actual_service_launch_monotonic + original15s, original_controller_begin + original100s)',
        'original_p_identity_and_allowed_argv_unchanged': True, 'different_invocation_or_terminal_state_fails_immediately': True,
        'original_first_identity_ambiguity_retained': True, 'signals_during_capture': 0,
        'source_body_or_objective_math_changes': False, 'old_failed_startup_is_not_a_rollout_reward': True}
    gpu.update(worker=descriptor(worker.__file__), CPU_proof=descriptor(proof), CPU_proof_source=descriptor(proof_source),
        service_templates=templates, episode_id='GRPO31BASEBRIDGEOCT08SEED5B',
        prospective_readout_path=str(HERE / (PREFIX + '-readout-preparation-v7.json')),
        source_sha256=source, known_returned_identity_capture_policy=policy,
        retained_exact_failed_seed5_startup=descriptor(failed), frozen_predecessor=descriptor(old_paths[0]))
    runtime['partial_gate'](gpu)
    gpu_desc = save(HERE / (PREFIX + '-preparation-v5.json'), gpu)
    manifest.update(label='grpo31_BASE_epoch_seed5_resume_20261008_v6',
        command=['/usr/bin/python3', str(Path(worker.__file__).resolve()), '--run', '--plan',
            str(HERE / (PREFIX + '-admitted-plan-v6.json')), '--output', '{output}'],
        source_sha256={**source, gpu_desc['path']: gpu_desc['sha256']},
        known_returned_identity_capture_policy=policy, frozen_predecessor=descriptor(old_paths[1]))
    manifest_desc = save(HERE / (PREFIX + '-manifest-preparation-v5.json'), manifest)
    cpu.update(reader=descriptor(reader.__file__), CPU_proof=descriptor(proof), CPU_proof_source=descriptor(proof_source),
        source_sha256={**cpu['source_sha256'], **source, gpu_desc['path']: gpu_desc['sha256'], manifest_desc['path']: manifest_desc['sha256']},
        exact_GPU_manifest_path=str(HERE / (PREFIX + '-manifest-v6.json')),
        exact_GPU_admitted_plan_path=str(HERE / (PREFIX + '-admitted-plan-v6.json')),
        GPU_job=str(HERE.parents[2] / 'benchmarks/results/training_perf/gpu_queue/jobs/grpo31_BASE_epoch_seed5_resume_20261008_v6'),
        command=['/usr/bin/python3', str(Path(reader.__file__).resolve()), '--run', '--plan',
            str(HERE / (PREFIX + '-readout-admitted-plan-v8.json')), '--output', str(HERE / (PREFIX + '-case-CURRENT-result-v4.json'))],
        original_GPU_preparation_unchanged=gpu_desc, known_returned_identity_capture_policy=policy,
        frozen_predecessor=descriptor(old_paths[2]))
    cpu_desc = save(HERE / (PREFIX + '-readout-preparation-v7.json'), cpu)
    print(json.dumps({'GPU_preparation': gpu_desc, 'manifest_preparation': manifest_desc, 'CPU_preparation': cpu_desc,
        'service_templates': templates, 'original_actual_prefix5_gate': 'PASS', 'status': 'HELD_ROOT_SEAL_REQUIRED'}, indent=2))


if __name__ == '__main__': main()
