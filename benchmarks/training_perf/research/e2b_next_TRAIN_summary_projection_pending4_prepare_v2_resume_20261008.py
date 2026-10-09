"""Freeze held original pending2..5 collector and strict independent readout."""
import copy
import json
from pathlib import Path

import e2b_next_TRAIN_summary_projection_pending4_resume_20261008 as worker
import e2b_next_TRAIN_summary_projection_pending4_readout_resume_20261008 as reader

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def read(path):
    return json.loads(Path(path).read_text())


def ref(path):
    return {'path': str(Path(path).absolute()), 'sha256': worker.sha(path)}


def write(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')


def main():
    old, prefix, first = worker.validate_prefix()
    proof = HERE / 'e2b-next-TRAIN7-summary-projection-pending4-CPU-proof-resume-20261008-v1.json'
    worker.require(read(proof)['status'] == 'PASS' and read(proof)['checks_passed'] == 24,
        'Actual bounded pending callback/source-inverse proof required')
    oldfile = HERE / 'e2b-next-TRAIN7-summary-projection-seed1-resume-20261008-preparation-v2.json'
    prep = read(oldfile)
    files = [Path(__file__), HERE / 'e2b_next_TRAIN_summary_projection_pending4_prepare_resume_20261008.py', HERE / 'e2b-next-TRAIN7-summary-projection-pending4-resume-20261008-preparation-v1.json', Path(worker.__file__), Path(reader.__file__), proof,
        HERE / 'e2b_next_TRAIN_summary_projection_pending4_CPU_proof_resume_20261008.py',
        oldfile, worker.PREFIX, Path(prefix['records'][0]['record']['path']),
        HERE / 'e2b-next-TRAIN7-summary-projection-seed1-resume-20261008-admitted-plan-v3.json',
        HERE / 'e2b-next-TRAIN7-summary-projection-seed1-resume-20261008-manifest-v3.json',
        HERE / 'e2b-next-TRAIN7-summary-projection-seed1-readout-resume-20261008-admitted-plan-v3.json',
        HERE / 'e2b-next-TRAIN7-summary-projection-seed1-resume-20261008-root-source-admission-v2.json']
    episode_dir = Path(prefix['records'][0]['record']['path']).parent
    files.extend(episode_dir / name for name in ('context_stats.json', 'context_requests.jsonl',
        'context_events.jsonl', 'summary-projection-witness.jsonl', 'trajectory.json'))
    job = Path(prefix['operation']['job'])
    files.extend(job / name for name in ('job.json', 'launch.json', 'receipt.json'))
    files.extend(job / 'worker' / name for name in ('executed-plan.json', 'prepared-packet.json', 'next-TRAIN-collector-controller.json'))
    files.extend(job / 'worker/cycle' / name for name in ('full-cycle-parent.json', 'runtime-packet.json'))
    sources = {}
    for path, digest in prep['source_sha256'].items():
        absolute = str(Path(path).absolute())
        worker.require(worker.sha(absolute) == digest and sources.get(absolute, digest) == digest,
            'Existing qualified source changed or normalized collision')
        sources[absolute] = digest
    sources.update({str(path.absolute()): worker.sha(path) for path in files})
    packet = copy.deepcopy(prep['packet'])
    packet.update(source_sha256=sources, cycle_id=first['cycle_id'])
    prep.update(schema='e2b_next_TRAIN_summary_projection_pending4_preparation_v1',
        worker=str(Path(worker.__file__)), worker_sha256=worker.sha(worker.__file__), packet=packet,
        source_sha256=sources, prospective_reader=ref(reader.__file__), planned_indices=worker.PENDING,
        pending_indices=worker.PENDING, earned_prefix={'path': str(worker.PREFIX), 'sha256': worker.PREFIX_SHA},
        actual_pending4_CPU_proof=ref(proof), already_earned_indices_not_recollected=[0, 1],
        earned_seed0_protocol_branch='untouched_no_summary_identity_proof',
        earned_seed1_protocol_branch='actual_visible_summary_projection_complete',
        expected_fresh_actor_epochs_this_job=1, independent_K6_binding_required_after_readout=True,
        default_off=True, dispatch_admitted=False, preparation_version=2,
        decision='Collect only original pending indices2..5 with one fresh same-initial-policy actor, original seeds/reset/task7/120s/8steps/512token/32768context and the qualified visible summary-input protocol. Retain any earned prefix if a later collector fails. No learner, update, export or reload.',
        hold_reason='Held for root source/archive/live-owner and resource review; completed earned0 and qualified seed1 are immutable separate epochs. K6 variance requires an independent typed binder after actual pending records close.',
        worstcase_cost='At most four original hard120s episodes (480s) plus original startup/owned cleanup, within unchanged parent1200/controller1290/queue1320 and GPU0/5CPU/64GiB. No expensive training or quality evaluation.')
    worker.summary_protocol_gate(prep, packet)
    pfile = HERE / 'e2b-next-TRAIN7-summary-projection-pending4-resume-20261008-preparation-v2.json'
    write(pfile, prep)
    manifest = read(HERE / 'e2b-next-TRAIN7-summary-projection-seed1-resume-20261008-manifest-preparation-v2.json')
    manifest.update(label='e2b_next_TRAIN7_summary_projection_pending4_resume_20261008_gpu0_v1',
        decision=prep['decision'], hold_reason=prep['hold_reason'],
        command=[str(ROOT / 'benchmarks/.venv/bin/python'), str(Path(worker.__file__)), '--plan',
            str(HERE / 'e2b-next-TRAIN7-summary-projection-pending4-resume-20261008-admitted-plan-v1.json'), '--output', '{output}', '--run'],
        source_sha256={**sources, str(pfile): worker.sha(pfile)})
    from gpu_queue import validate
    validate(manifest)
    mfile = HERE / 'e2b-next-TRAIN7-summary-projection-pending4-resume-20261008-manifest-preparation-v2.json'
    write(mfile, manifest)
    cpu = read(HERE / 'e2b-next-TRAIN7-summary-projection-seed1-readout-resume-20261008-preparation-v2.json')
    cpu.update(reader=str(Path(reader.__file__)), reader_sha256=worker.sha(reader.__file__),
        expected_job_label=manifest['label'], source_sha256={**sources, str(pfile): worker.sha(pfile)},
        earned_prefix=prep['earned_prefix'], actual_pending4_CPU_proof=ref(proof), operation=None,
        proposed_CPU_output=str(HERE / 'e2b-next-TRAIN7-summary-projection-pending4-readout-resume-20261008-result-v1.json'),
        decision='Read exact root queue/archive and original actual q/action masks/terminal rewards/owned cleanup for pending2..5; verify complete projected-source coverage on actual summary use. Retain partial earned prefix, and leave K6 variance and any learner admission to a separate typed binder.',
        hold_reason=prep['hold_reason'], default_off=True, dispatch_admitted=False, preparation_version=2)
    cfile = HERE / 'e2b-next-TRAIN7-summary-projection-pending4-readout-resume-20261008-preparation-v2.json'
    write(cfile, cpu)
    print(json.dumps({'status': 'FROZEN_HELD_PENDING4_SUMMARY_PROJECTION', 'GPUpreparation': ref(pfile),
        'manifest': ref(mfile), 'CPUpreparation': ref(cfile), 'worker': ref(worker.__file__),
        'reader': ref(reader.__file__), 'CPUproof': ref(proof), 'sourcepins': len(sources),
        'queue_validate': 'PASS_absolute_source_paths'}, indent=2))


if __name__ == '__main__':
    main()
