"""Prepare held seed1 summary-projection collector and independent CPU readout."""
import copy
import json
from pathlib import Path

import e2b_next_TRAIN_summary_projection_seed1_resume_20261008 as worker
import e2b_next_TRAIN_summary_projection_seed1_readout_resume_20261008 as reader
import e2b_summary_visible_projection_resume_20261008 as projection

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def read(path):
    return json.loads(Path(path).read_text())


def ref(path):
    return {'path': str(path), 'sha256': worker.sha(path)}


def write(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')


def main():
    prefix, record = worker.validate_prefix()
    audit = read(worker.AUDIT)
    proof = HERE / 'e2b-next-TRAIN7-summary-projection-seed1-CPU-proof-resume-20261008-v1.json'
    proof_source = HERE / 'e2b_next_TRAIN_summary_projection_seed1_CPU_proof_resume_20261008.py'
    worker.require(read(proof)['status'] == 'PASS' and read(proof)['checks_passed'] == 19,
                   'Actual bounded integration proof required')
    oldfile = HERE / 'e2b-next-TRAIN-group-resume-20261008-preparation-v2.json'
    old = read(oldfile)
    files = [Path(__file__), Path(worker.__file__), Path(reader.__file__), Path(projection.__file__),
             worker.AUDIT, worker.PREFIX, proof, proof_source, Path(audit['replay_packet']['path']),
             Path(prefix['records'][0]['record']['path']), oldfile]
    sources = {**old['source_sha256'], **audit['source_sha256'], **{str(path): worker.sha(path) for path in files}}
    packet = copy.deepcopy(old['packet'])
    packet.update(source_sha256=sources, cycle_id=record['cycle_id'], summary_input_protocol=projection.CONTRACT)
    prep = copy.deepcopy(old)
    prep.update(schema='e2b_next_TRAIN_summary_projection_seed1_preparation_v1',
        worker=str(Path(worker.__file__)), worker_sha256=worker.sha(worker.__file__), packet=packet,
        source_sha256=sources, prospective_reader=ref(Path(reader.__file__)),
        planned_indices=[1], pending_indices=[1], all6_new_actual_epoch_required=False,
        earned_prefix={'path': str(worker.PREFIX), 'sha256': worker.PREFIX_SHA},
        original_raw_protocol_failure_retained=True, summary_input_protocol=projection.CONTRACT,
        original_all_raw_character_summary_contract_passed=False,
        auxiliary_summary_input_protocol_changed=True, actor_sampling_or_RL_objective_or_q_masks_changed=False,
        old_prefix0_no_summary_branch_identity_proof=ref(worker.AUDIT),
        actual_projection_CPU_proof=ref(proof), current_projection_CPU_audit=ref(worker.AUDIT),
        learner_or_optimizer_or_K6_variance_or_quality_admitted=False, automatic_promotion=False,
        default_off=True, dispatch_admitted=False,
        decision='Collect only original pending seed1 after an exact fresh reset, under the explicit original-prepare-messages summary-input protocol. Decide whether the actual 120s/8step/512token episode completes with original q, masks, grading and owned cleanup. No synthetic or recovered original failed reward.',
        hold_reason='Held for root exact source/resource/live-owner review and prospective strict CPU readout binding. Candidate auxiliary input protocol is new; the original all-raw-character failure remains unchanged.',
        worstcase_cost='One original seed1 hard120s collector plus original startup and owned cleanup; unchanged parent1200/controller1290/queue1320 resource ceilings. This is a bounded real-episode screen, with no learner or quality promotion.',
        preparation_version=1)
    worker.summary_protocol_gate(prep, packet)
    pfile = HERE / 'e2b-next-TRAIN7-summary-projection-seed1-resume-20261008-preparation-v1.json'
    write(pfile, prep)
    manifest = read(HERE / 'e2b-next-TRAIN-group-resume-20261008-manifest-preparation-v2.json')
    manifest.update(label='e2b_next_TRAIN7_summary_projection_seed1_resume_20261008_gpu0_v1',
        decision=prep['decision'], hold_reason=prep['hold_reason'],
        command=[str(ROOT / 'benchmarks/.venv/bin/python'), str(Path(worker.__file__)), '--plan',
                 str(HERE / 'e2b-next-TRAIN7-summary-projection-seed1-resume-20261008-admitted-plan-v1.json'), '--output', '{output}', '--run'],
        source_sha256={**sources, str(pfile): worker.sha(pfile)})
    mfile = HERE / 'e2b-next-TRAIN7-summary-projection-seed1-resume-20261008-manifest-preparation-v1.json'
    write(mfile, manifest)
    cpu = read(HERE / 'e2b-next-TRAIN-group-readout-resume-20261008-preparation-v2.json')
    cpu.update(reader=str(Path(reader.__file__)), reader_sha256=worker.sha(reader.__file__),
        expected_job_label=manifest['label'], source_sha256={**sources, str(pfile): worker.sha(pfile)},
        summary_input_protocol=projection.CONTRACT, actual_projection_CPU_proof=ref(proof),
        current_projection_CPU_audit=ref(worker.AUDIT), earned_prefix=prep['earned_prefix'],
        proposed_CPU_output=str(HERE / 'e2b-next-TRAIN7-summary-projection-seed1-readout-resume-20261008-result-v1.json'),
        decision='Read exact closed seed1 queue/archive, original actual density/action masks/terminal grade/owned cleanup, and every projected source chunk against durable raw history. Report actual projection-branch use separately from episode success; no original protocol, K6 or quality promotion.',
        default_off=True, dispatch_admitted=False, preparation_version=1, operation=None)
    cfile = HERE / 'e2b-next-TRAIN7-summary-projection-seed1-readout-resume-20261008-preparation-v1.json'
    write(cfile, cpu)
    print(json.dumps({'status': 'FROZEN_HELD_SEED1_SUMMARY_INPUT_VARIANT',
        'GPUpreparation': ref(pfile), 'manifest': ref(mfile), 'CPUpreparation': ref(cfile),
        'worker': ref(Path(worker.__file__)), 'reader': ref(Path(reader.__file__)),
        'CPUproof': ref(proof), 'retained_input_audit': ref(worker.AUDIT), 'sourcepins': len(sources)}, indent=2))


if __name__ == '__main__':
    main()
