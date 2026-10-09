"""Default-off source preparation of bounded independently prescribed TRAIN epochs."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import grpo31_base_epoch_remaining_binder_TRAIN_service_resume_20261008 as service
import grpo31_base_epoch_remaining_binder_TRAIN_supervisor_resume_20261008 as worker
import grpo31_base_epoch_remaining_binder_TRAIN_readout_resume_20261008 as reader

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PACKET = service.d.PLAN


def sha(path):
    with Path(path).open('rb') as stream: return hashlib.file_digest(stream, 'sha256').hexdigest()


def link(path): return {'path': str(Path(path).resolve()), 'sha256': sha(path)}


def write(path, value):
    with path.open('x') as stream: json.dump(value, stream, indent=2, allow_nan=False); stream.write('\n')
    return link(path)


def source_packet():
    original = HERE / 'grpo31-genuine-episode-resume-20261008-source-packet-v2.json'
    value = json.loads(original.read_text()); sources = dict(value['source_sha256'])
    for relative, digest in sources.items():
        if sha(ROOT / relative) != digest: raise ValueError('Frozen original native source changed: ' + relative)
    for path in sorted(HERE.glob('grpo31_base_epoch_remaining_binder_TRAIN*.py')):
        if '_CPU_proof_' in path.name: continue
        sources[str(path.relative_to(ROOT))] = sha(path)
    site = HERE / 'grpo31_base_epoch_remaining_binder_TRAIN_site_resume_20261008/sitecustomize.py'
    sources[str(site.relative_to(ROOT))] = sha(site)
    for path in (worker.PRESPEC, Path(__file__),
        HERE / 'grpo31_base_epoch_remaining_binder_seed5_supervisor_v5_resume_20261008.py',
        HERE / 'grpo31-base-remaining-independent-TRAIN-learner-resume-20261008-source-candidate-v1.json'):
        sources[str(path.relative_to(ROOT))] = sha(path)
    identity = HERE / 'grpo31-current-BASE-model-full-hash-and-identity-resume-20261008-result-v1.json'
    if sha(identity) != '68c76bfd4686c0a979fd34627e64d85540825af94ae4e1dd426685b8f724dc1b':
        raise ValueError('Genuine current freshly full-hashed immutable BASE identity changed')
    sources[str(identity.relative_to(ROOT))] = sha(identity)
    value.update(schema='grpo31_TRAIN_stable_epoch_source_packet_v1', source_sha256=dict(sorted(sources.items())),
        created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        independently_prescribed_TRAIN_group=link(worker.PRESPEC), original_source_packet=link(original),
        retained_full_hash_receipt=link(identity), binding_scope=worker.SCOPE,
        group_contract_kind='grpo31_TRAIN_stable_policy_epoch_group_v1',
        scope='Independent original TRAIN#6 rich_3882, immutable BASE and six prescribed seeds. One actual3300s PP1+PP3 epoch may serve only complete next attempts passing the unchanged2340s lifetime margins; between attempts a new real epoch may be admitted. No task5 six-distinct-owner or training quality inheritance.',
        actual_TRAIN_outcomes_read=False, optimizer_admission=False, K6_admission=False, full_cycle_admission=False, quality_admission=False,
        numeric_episode_observation_budget={'record_limit': 786432, 'file_byte_limit': 960 * 2**20,
            'every_observation_recorded': True, 'cap_exceeded_is_a_failure': True,
            'healthy_path_allowance_per_prescribed_attempt': 131072, 'maximum_prescribed_attempts_per_epoch': 6,
            'source_derivation': 'Original healthy path60*(2048output+32prefillchunks)+256startup capacity=125056 observations; six131072 engineering allocations cover all six healthy attempts. Internal extra executions are bounded by explicit fail-closed count/byte ceilings; no retry bound theorem or dropped rows.',
            'stream_every_actual_row_on_CPU': True, 'no_repeat_observer_scan_for_density_chunks': True,
            'reserve_bytes': 2 * 2**30, 'native_math_or_density_threshold_changes': False})
    return write(PACKET, value)


def templates(epoch):
    prefix = worker.names(epoch); records = {}
    for name, role, identity, port in (('acting', 'actor', 'RESUMHEADPP1TRAINRICH3882E' + str(epoch) + 'OCT08A', 8081),
        ('summary', 'compactor', 'RESUMFROZENTRAINRICH3882E' + str(epoch) + 'OCT08A', 8082)):
        value = service.build(role, identity, port, False)
        if Path(value['resource_request']['artifact_root']).exists() or service.private_tmp(identity).exists():
            raise ValueError('Fresh independent TRAIN service artifact/privateTMP required')
        records[name] = write(HERE / (prefix + '-' + name + '-held-service-template-v1.json'), value)
    return records


def held(epoch, actual_templates, proof):
    prefix = worker.names(epoch)
    if epoch != 0: raise ValueError('Later epochs require actual root-earned contiguous prefix before materialization')
    prior = HERE / 'grpo31-base-epoch-group-seed5-resume-20261008-preparation-v5.json'
    base = json.loads(prior.read_text()); sources = dict(base['source_sha256'])
    sources.update({str(ROOT / key): value for key, value in json.loads(PACKET.read_text())['source_sha256'].items()})
    sources.update({str(PACKET): sha(PACKET), str(proof): sha(proof),
        **{value['path']: value['sha256'] for value in actual_templates.values()}})
    proof_source = json.loads(Path(proof).read_text())['proof_source']
    sources[proof_source['path']] = proof_source['sha256']
    for field in ('prior_partial_group', 'bounded_attempt_index', 'frozen_skeleton_predecessor', 'frozen_predecessor',
        'held_skeleton_materialization_policy', 'supersedes_exact_template_metadata_only'):
        base.pop(field, None)
    base.update(schema='grpo31_independent_TRAIN_actual_epoch_preparation_v1', created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        default_off=True, dispatch_admitted=False, source_sha256=dict(sorted(sources.items())),
        task={'task_number': 6, 'instance_id': 'rich_3882', 'partition': 'train'}, epoch_index=0, bounded_attempt_index=0,
        initial_completed_attempts=0, pending_attempt_indices=list(range(6)),
        group_contract_kind='grpo31_TRAIN_stable_policy_epoch_group_v1',
        independently_prescribed_TRAIN_group=link(worker.PRESPEC), service_templates=actual_templates,
        episode_id='GRPO31TRAINRICH3882E0OCT08A', worker=link(worker.__file__), CPU_proof=link(proof),
        source_prespecified_trigger='Root confirms original task5 complete uniform K6 before admitting this independent TRAIN group.',
        objective_or_timeout_or_reward_changes=False, original_6_distinct_epoch_qualification_inherited=False,
        original_successful_episodes_are_not_repeated=True,
        decision='Collect as many next independent prescribed original TRAIN attempts as real remaining unchanged service/controller lifetimes permit. Leave unstarted seeds pending without rewards; actual CURRENT export and stable-or-multiple-owner K6 assembly remain separate root-admitted CPU steps.',
        command=['/usr/bin/python3', str(Path(worker.__file__).resolve()), '--run', '--plan', str(HERE / (prefix + '-admitted-plan-v2.json')), '--output', '{output}'])
    gpu_prep = write(HERE / (prefix + '-preparation-v1.json'), base)
    manifest = json.loads((HERE / 'grpo31-base-epoch-group-seed5-resume-20261008-manifest-preparation-v5.json').read_text())
    for field in ('frozen_skeleton_predecessor', 'frozen_predecessor', 'held_skeleton_materialization_policy'):
        manifest.pop(field, None)
    manifest.update(default_off=True, dispatch_admitted=False, label='grpo31_TRAIN_rich3882_epoch0_resume_20261008_v1',
        source_sha256=dict(base['source_sha256'], **{gpu_prep['path']: gpu_prep['sha256']}),
        command=base['command'], decision=base['decision'], original_6_distinct_epoch_qualification_inherited=False)
    gpu_manifest = write(HERE / (prefix + '-manifest-preparation-v1.json'), manifest)
    cpu_preps = []
    for mode in ('audit', 'chunk', 'join'):
        cpu = {'schema': 'grpo31_original_TRAIN_epoch_CPU_' + mode + '_preparation_v1', 'default_off': True, 'dispatch_admitted': False,
            'epoch_index': 0, 'mode': mode, 'reader': link(reader.__file__), 'CPU_proof': link(proof),
            'source_sha256': dict(base['source_sha256'], **{gpu_prep['path']: gpu_prep['sha256'], gpu_manifest['path']: gpu_manifest['sha256']}),
            'resources': {'max_threads': 2, 'math_threads': 1, 'max_RAM_bytes': 2 * 2**30, 'worker_seconds': 110, 'external_seconds': 120,
                'GPU_HTTP_framework_calls': 0, 'root_selected_inherited_affinity_required': True},
            'chunk_call_ceiling': reader.CHUNK_CALLS, 'original_density_limits': {'mean_abs': .02, 'max_abs': .1},
            'optimizer_admission': False, 'quality_admission': False,
            'GPU_exact_manifest_path': str(HERE / (prefix + '-manifest-v1.json')),
            'GPU_exact_admitted_plan_path': str(HERE / (prefix + '-admitted-plan-v2.json')),
            'root_additions_allowed': ['root_source_admission', 'GPU_manifest', 'GPU_admitted_plan'] +
                (['observer_audit', 'attempt_index', 'call_start', 'call_count'] if mode == 'chunk'
                    else ['observer_audit', 'attempt_index', 'CURRENT_chunks'] if mode == 'join' else []),
            'command': ['/usr/bin/python3', str(Path(reader.__file__).resolve()), '--run', '--mode', mode, '--epoch', '0',
                '--plan', str(HERE / (prefix + '-readout-' + mode + '-admitted-plan-v2.json')), '--output', '{root_append_only_actual_output}']}
        cpu_preps.append(write(HERE / (prefix + '-readout-' + mode + '-preparation-v1.json'), cpu))
    return {'GPU_preparation': gpu_prep, 'GPU_manifest_preparation': gpu_manifest, 'CPU_preparations': cpu_preps}


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--source-only', action='store_true')
    parser.add_argument('--seal-held', action='store_true'); parser.add_argument('--proof', type=Path); args = parser.parse_args()
    if args.source_only:
        print(json.dumps({'source_packet': source_packet(), 'templates': templates(0)}, indent=2))
    elif args.seal_held:
        if args.proof is None or json.loads(args.proof.read_text())['status'] != 'PASS': raise ValueError('Bounded qualified source proof required')
        links = {name: link(HERE / (worker.names(0) + '-' + name + '-held-service-template-v1.json')) for name in ('acting', 'summary')}
        print(json.dumps(held(0, links, args.proof), indent=2))
    else: print('{"status":"DEFAULT_OFF","GPU_HTTP_framework_rollout_calls":0}')


if __name__ == '__main__': main()
