"""Create-only held epoch1 routes to the frozen original TRAIN collector/readers."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import grpo31_base_epoch_remaining_binder_TRAIN_supervisor_v2_resume_20261008 as worker
import grpo31_base_epoch_remaining_binder_TRAIN_readout_v3_resume_20261008 as reader
import grpo31_base_epoch_remaining_binder_TRAIN_service_resume_20261008 as service

HERE = Path(__file__).resolve().parent


def sha(path):
    with Path(path).open('rb') as stream: return hashlib.file_digest(stream, 'sha256').hexdigest()


def link(path): return {'path': str(Path(path).resolve()), 'sha256': sha(path)}


def read(path): return json.loads(Path(path).read_text())


def write(path, value):
    with path.open('x') as stream: json.dump(value, stream, indent=2, allow_nan=False); stream.write('\n')
    return link(path)


def seal():
    old = worker.names(0); new = worker.names(1)
    base = copy.deepcopy(read(HERE / (old + '-preparation-v2.json'))); sources = dict(base['source_sha256'])
    prior = HERE / (new + '-prior-typed-prefix4-result-v1.json'); group = read(prior)
    base.update(epoch_index=1, bounded_attempt_index=4, initial_completed_attempts=4,
        pending_attempt_indices=[4, 5], completed_attempts_reused=4,
        prior_partial_group={**link(prior), 'source_admission': group['original_root_source_authority']},
        episode_id='GRPO31TRAINRICH3882E1OCT08A',
        pending_prerequisite_before_dispatch='ROOT_REVIEW_OF_ACTUAL_TYPED_PREFIX4_AND_FRESH_EPOCH1_PACKET',
        actual_TRAIN_outcomes_read=True,
        source_prespecified_trigger='Original four ordered TRAIN CURRENT joins typed by unchanged stable assembly; only original pending seeds4/5 in a distinct fresh owner epoch under the same initial BASE.',
        held_metadata_predecessor=link(HERE / (old + '-preparation-v2.json')),
        command=['/usr/bin/python3', str(Path(worker.__file__).resolve()), '--run', '--plan',
            str(HERE / (new + '-admitted-plan-v3.json')), '--output', '{output}'],
        prospective_readouts={mode: str(HERE / (new + '-readout-' + mode + '-preparation-v3.json')) for mode in ('audit', 'chunk', 'join')})
    for name, role, identity, port in (('acting', 'actor', 'RESUMHEADPP1TRAINRICH3882E1OCT08A', 8081),
            ('summary', 'compactor', 'RESUMFROZENTRAINRICH3882E1OCT08A', 8082)):
        value = write(HERE / (new + '-' + name + '-held-service-template-v1.json'), service.build(role, identity, port, False))
        base['service_templates'][name] = value; sources[value['path']] = value['sha256']
    for path in (Path(__file__), prior, HERE / (new + '-prior-typed-prefix4-CPU-receipt-v1.json'),
            Path(reader.__file__), HERE / (old + '-readout-CURRENT-exports-summary-v1.json'),
            HERE / (old + '-readout-typed-prefix4-preparation-v1.json')):
        sources[str(path.resolve())] = sha(path)
    for export in group['export_bindings']:
        sources[export['path']] = export['sha256']
        for key in ('source_admission', 'actual_CPU_plan'): sources[export[key]['path']] = export[key]['sha256']
    base['source_sha256'] = dict(sorted(sources.items())); worker.prescribed_gate(base)
    gpu = write(HERE / (new + '-preparation-v2.json'), base)
    manifest = copy.deepcopy(read(HERE / (old + '-manifest-preparation-v2.json')))
    manifest.update(label='grpo31_TRAIN_rich3882_epoch1_resume_20261008_v2', command=base['command'],
        source_sha256={**base['source_sha256'], gpu['path']: gpu['sha256']})
    mf = write(HERE / (new + '-manifest-preparation-v2.json'), manifest); cpus = {}
    for mode in ('audit', 'chunk', 'join'):
        value = copy.deepcopy(read(HERE / (old + '-readout-' + mode + '-preparation-v3.json')))
        value.update(epoch_index=1, GPU_exact_manifest_path=str(HERE / (new + '-manifest-v2.json')),
            GPU_exact_admitted_plan_path=str(HERE / (new + '-admitted-plan-v3.json')),
            held_predecessor=link(HERE / (old + '-readout-' + mode + '-preparation-v3.json')),
            source_sha256={**base['source_sha256'], gpu['path']: gpu['sha256'], mf['path']: mf['sha256']},
            command=['/usr/bin/python3', str(Path(reader.__file__).resolve()), '--run', '--mode', mode,
                '--epoch', '1', '--plan', str(HERE / (new + '-readout-' + mode + '-admitted-plan-v4.json')),
                '--output', '{root_append_only_actual_output}'])
        value['exact_actual_route_contract'] = 'Frozen reader-v3, epoch1: audit actual-v4; chunk actual-attempt4/5-callsS-v4 at8-call boundaries,count1..8; join actual-attempt4/5-v4 consumes complete earned chunks. Root binds closed archive and observer results, without future q/reward assumptions.'
        cpus[mode] = write(HERE / (new + '-readout-' + mode + '-preparation-v3.json'), value)
    return {'GPU': gpu, 'manifest': mf, 'CPU': cpus}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--seal-held', action='store_true')
    if parser.parse_args().seal_held: print(json.dumps(seal(), indent=2))
    else: print('{"status":"DEFAULT_OFF","GPU_HTTP_framework_calls":0}')
