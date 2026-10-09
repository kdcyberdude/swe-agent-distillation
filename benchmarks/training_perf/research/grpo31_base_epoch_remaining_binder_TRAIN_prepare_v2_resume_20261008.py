"""Append clean independent TRAIN held metadata; no old task5 outcome fields."""
import argparse
import copy
import json
from pathlib import Path
import time

import grpo31_base_epoch_remaining_binder_TRAIN_prepare_resume_20261008 as prior
import grpo31_base_epoch_remaining_binder_TRAIN_supervisor_v2_resume_20261008 as worker
import grpo31_base_epoch_remaining_binder_TRAIN_readout_v2_resume_20261008 as reader

HERE = prior.HERE
ROOT = prior.ROOT


def values(proof):
    prefix = worker.names(0); old = HERE / (prefix + '-preparation-v1.json')
    base = json.loads(old.read_text())
    drop = ('verification', 'prospective_readout_path', 'per_attempt_epoch_binding_policy', 'continuation_group_status',
        'next_attempt_current_export_and_latest_prefix_handoff_required', 'completed_attempts_reused',
        'original_completed_rewards_not_repaired', 'pending_prerequisite_before_dispatch', 'exact_source_seams',
        'CPU_proof_source', 'execute_CLI_repair', 'supersedes_CLI_packet_only', 'retained_failed_CLI_phase',
        'retained_exact_failed_seed5_startup', 'retained_source_review_blocker')
    for field in drop: base.pop(field, None)
    witness = json.loads(Path(proof).read_text()); source = {str(Path(path).resolve()): digest for path, digest in base['source_sha256'].items()}
    for path in (Path(__file__).resolve(), Path(worker.__file__).resolve(), Path(reader.__file__).resolve(),
        Path(proof).resolve(), Path(witness['proof_source']['path'])):
        source[str(path)] = prior.sha(path)
    source.update(witness['current_V2_sampler_RNG_source_pins'])
    base.update(created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), source_sha256=dict(sorted(source.items())),
        source_packet=prior.link(prior.PACKET), worker=prior.link(worker.__file__), CPU_proof=prior.link(proof),
        held_metadata_predecessor=prior.link(old),
        verification='Real original TRAIN task/grader/ACTING CURRENT .02 mean/.10 max/source/capacity/owner gates. All actual epoch observer rows audited once, then original CURRENT exported in bounded8-call CPU chunks. No task5 preceding rewards, no inherited six-distinct-owner qualification.',
        numeric_episode_observation_budget=json.loads(prior.PACKET.read_text())['numeric_episode_observation_budget'],
        prospective_readouts={mode: str(HERE / (prefix + '-readout-' + mode + '-preparation-v2.json')) for mode in ('audit', 'chunk', 'join')},
        completed_attempts_reused=0, pending_prerequisite_before_dispatch='ROOT_REVIEW_AND_ORIGINAL_TASK5_UNIFORM_GROUP_CONFIRMATION',
        actual_TRAIN_outcomes_read=False,
        exact_source_seams={'worker': 'Frozen persistent actual execute unchanged; held preparation-v2/admitted-plan-v3/current worker path only.',
            'episode': 'Original six prescribed rows/run_attempt plus separately qualified task6 cleanup; explicit current-index gate and TRAIN source routes.',
            'reader': 'Original strict archive and CURRENT math unchanged; explicit typed shared epoch audit and8-call CURRENT chunks with whole-episode joins.'},
        command=['/usr/bin/python3', str(Path(worker.__file__).resolve()), '--run', '--plan', str(HERE / (prefix + '-admitted-plan-v3.json')), '--output', '{output}'])
    manifest = json.loads((HERE / (prefix + '-manifest-preparation-v1.json')).read_text())
    manifest.pop('supersedes_exact_template_metadata_only', None)
    manifest.update(label='grpo31_TRAIN_rich3882_epoch0_resume_20261008_v2', command=base['command'])
    cpus = {}
    for mode in ('audit', 'chunk', 'join'):
        cpu = json.loads((HERE / (prefix + '-readout-' + mode + '-preparation-v1.json')).read_text())
        cpu.update(reader=prior.link(reader.__file__), CPU_proof=prior.link(proof),
            GPU_exact_manifest_path=str(HERE / (prefix + '-manifest-v2.json')),
            GPU_exact_admitted_plan_path=str(HERE / (prefix + '-admitted-plan-v3.json')),
            command=['/usr/bin/python3', str(Path(reader.__file__).resolve()), '--run', '--mode', mode, '--epoch', '0',
                '--plan', str(HERE / (prefix + '-readout-' + mode + '-admitted-plan-v3.json')), '--output', '{root_append_only_actual_output}'])
        cpus[mode] = cpu
    return base, manifest, cpus


def seal(proof):
    base, manifest, cpus = values(proof); prefix = worker.names(0)
    gpu = prior.write(HERE / (prefix + '-preparation-v2.json'), base)
    manifest['source_sha256'] = dict(base['source_sha256'], **{gpu['path']: gpu['sha256']})
    mf = prior.write(HERE / (prefix + '-manifest-preparation-v2.json'), manifest)
    links = {}
    for mode, cpu in cpus.items():
        cpu['source_sha256'] = dict(base['source_sha256'], **{gpu['path']: gpu['sha256'], mf['path']: mf['sha256']})
        links[mode] = prior.write(HERE / (prefix + '-readout-' + mode + '-preparation-v2.json'), cpu)
    return {'GPU_preparation': gpu, 'GPU_manifest_preparation': mf, 'CPU_preparations': links}


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--seal-held', action='store_true'); parser.add_argument('--proof', type=Path)
    args = parser.parse_args()
    if not args.seal_held: print('{"status":"DEFAULT_OFF","GPU_HTTP_framework_calls":0}'); return
    if args.proof is None or json.loads(args.proof.read_text())['status'] != 'PASS': raise ValueError('Actual completed source proof required')
    print(json.dumps(seal(args.proof), indent=2))


if __name__ == '__main__': main()
