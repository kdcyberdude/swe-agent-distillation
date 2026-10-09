"""Freeze held typed K6 binder; actual pending readout is bound only after it closes."""
import json
from pathlib import Path

import e2b_next_TRAIN_summary_projection_pending4_binder_resume_20261008 as binder

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(Path(path).read_text())


def ref(path):
    return {'path': str(Path(path).absolute()), 'sha256': binder.sha(path)}


def main():
    cpu_proof = HERE / 'e2b-next-TRAIN7-summary-projection-pending4-binder-CPU-proof-resume-20261008-v2.json'
    archive_proof = HERE / 'e2b-next-TRAIN7-summary-projection-pending4-archive-CPU-proof-resume-20261008-v1.json'
    binder.require(read(cpu_proof)['status'] == read(archive_proof)['status'] == 'PASS'
        and read(cpu_proof)['checks_passed'] == 27 and read(archive_proof)['checks_passed'] == 14,
        'Actual bounded binder and exact archive-admission proofs required')
    pfile = HERE / 'e2b-next-TRAIN7-summary-projection-pending4-resume-20261008-preparation-v2.json'
    files = [Path(__file__), Path(binder.__file__), cpu_proof, archive_proof, pfile,
        HERE / 'e2b_next_TRAIN_summary_projection_pending4_binder_CPU_proof_resume_20261008.py',
        HERE / 'e2b_next_TRAIN_summary_projection_pending4_archive_CPU_proof_resume_20261008.py',
        HERE / 'e2b-next-TRAIN7-summary-projection-pending4-resume-20261008-manifest-preparation-v2.json',
        HERE / 'e2b-next-TRAIN7-summary-projection-pending4-readout-resume-20261008-preparation-v2.json']
    sources = {**read(pfile)['source_sha256'], **{str(path): binder.sha(path) for path in files}}
    prep = {'schema': 'e2b_original_TRAIN7_projection_typed_K6_preparation_v1',
        'reader': str(Path(binder.__file__)), 'reader_sha256': binder.sha(binder.__file__), 'source_sha256': sources,
        'pending_readout': None,
        'proposed_pending_readout': str(HERE / 'e2b-next-TRAIN7-summary-projection-pending4-readout-resume-20261008-result-v1.json'),
        'proposed_CPU_output': str(HERE / 'e2b-next-TRAIN7-summary-projection-pending4-binder-resume-20261008-result-v1.json'),
        'GPUpreparation': ref(pfile), 'binder_CPU_proof': ref(cpu_proof), 'archive_CPU_proof': ref(archive_proof),
        'resources': {'CPU_threads': 1, 'host_RAM_GiB': 2, 'worker_seconds': 110, 'controller_seconds': 120, 'GPUs': []},
        'late_root_binding_fields': ['pending_readout'], 'default_off': True, 'dispatch_admitted': False,
        'automatic_promotion': False, 'actual_K6_or_variance_or_optimizer_or_quality_qualified': False,
        'summary_input_protocol': binder.worker.projection.CONTRACT,
        'original_raw_protocol_failure_retained': True, 'learner8192_guard_unchanged': True,
        'decision': 'Bind each earned original task7 record exactly once to its real actor epoch and common initial policy, after independent actual q/grader/visible-summary/owned-cleanup readout. Compute original K6 reward variance only if all six actual records exist; preserve the original zero-variance skip. No learner, export, reload, quality or speed promotion.',
        'hold_reason': 'The original pending2..5 actual readout does not exist yet. Root must pin its exact hash and the fresh CPU admission source closure after the GPU job and strict readout close.'}
    output = HERE / 'e2b-next-TRAIN7-summary-projection-pending4-binder-resume-20261008-preparation-v1.json'
    with output.open('x') as stream:
        json.dump(prep, stream, indent=2, sort_keys=True, allow_nan=False); stream.write('\n')
    print(json.dumps({'status': 'FROZEN_HELD_TYPED_K6_BINDER', 'CPUpreparation': ref(output),
        'binder': ref(binder.__file__), 'CPUproof': ref(cpu_proof), 'archiveproof': ref(archive_proof),
        'sourcepins': len(sources)}, indent=2))


if __name__ == '__main__':
    main()
