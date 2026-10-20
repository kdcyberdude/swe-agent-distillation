"""Retain the independently closed, failed q3 model witnesses without promotion."""
import hashlib
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
BASE = HERE.parents[1]


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


if __name__ == '__main__':
    manifest = read(HERE/'closure_job.json')
    job = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/manifest['label']
    receipt = read(job/'receipt.json')
    assert read(job/'job.json')==manifest
    assert receipt['exit_code']==0 and receipt['reason']=='completed' and not receipt['timed_out']
    assert not receipt.get('resource_violation')
    assert read(job/'launch.json')['source_sha256']==manifest['source_sha256']
    for path,digest in manifest['source_sha256'].items():
        assert sha(path)==digest and sha(job/'sources'/digest)==digest
    closed = read(HERE/'closed_audit_v502_cache.json')
    assert not closed['witness_passed'] and not closed['serving_trial_admitted']
    assert not closed['task_accuracy_qualified']
    assert {row['architecture'] for row in closed['per_architecture']}=={'sm120','sm89'}
    summaries=[]
    for row in closed['per_architecture']:
        arch=row['architecture']
        record = BASE/f'runs_MTP2_M32_query3_{arch}_v502_cache'
        assert read(record/'closed_audit_v502_cache.json')==row
        assert not row['witness_passed']
        original = row['original_receipt']
        assert original['exit_code']==1 and not original['timed_out']
        assert original['reason']=='completed' and not original.get('resource_violation')
        recipe=read(HERE/f'{arch}_job.json')
        assert read(record/'job.json')==recipe
        for digest in set(recipe['source_sha256'].values()):
            assert sha(record/'source_snapshots'/digest)==digest
        result=read(record/'outputs/results.json')
        assert not result['passed'] and result['draft_tokens']==2
        comparison=row['fresh_comparison']
        assert comparison==result['comparison'] and not comparison['passed']
        assert comparison['native_repeat_passed'] and not comparison['candidate_passed']
        assert comparison['failure_category']=='candidate_output_or_stop_difference'
        cases=comparison['cases']
        assert len(cases)==125 and all(case['native_repeat_passed'] for case in cases)
        assert all(case['candidate_passed'] for case in cases[:5])
        assert sum(case['candidate_passed'] for case in cases)==45
        assert row['fresh_reconciliation']==result['reconciliation']
        assert row['fresh_reconciliation']['completed_requests']==375
        for raw in row['raw_ledgers']:
            assert Path(raw['path']).stat().st_size==raw['bytes'] and sha(raw['path'])==raw['sha256']
        for path in record.rglob('*'):
            if path.is_file(): assert not path.is_symlink() and path.stat().st_size<=64*2**20
        summaries.append(dict(architecture=arch,source_pins=row['source_pins_verified'],
            native_equal_cases=125,candidate_equal_cases=45,original_controls_equal=5,
            reconciled_responses=375,witness_passed=False,original_receipt=original))
    loader=importlib.util.spec_from_file_location('archive_CPU',HERE.parent/'retain_closed_setup_v490.py')
    archive=importlib.util.module_from_spec(loader)
    loader.loader.exec_module(archive)
    retained=archive.retain(manifest['label'],'runs_MTP2_M32_query3_closure_CPU_v502_cache')
    report=dict(passed=True,CPU_source_pins_verified=len(manifest['source_sha256']),
        original_CPU_receipt=receipt,CPU_archive=retained,per_architecture=summaries,
        original_failed_witnesses_preserved=True,raw_ledgers_rehashed=True,
        witness_passed=False,serving_trial_admitted=False,task_quality_loss_inferred=False,
        source_sha256=sha(Path(__file__)),
        scope='Retention and independent analysis succeeded; both predeclared model token gates failed. '
              'All failed outputs, native controls, source snapshots and375-response reconciliations remain. '
              'No MFU, serving, task-quality or numerical-gate promotion follows.')
    with (HERE/'complete_model_retention.json').open('x') as stream:
        stream.write(json.dumps(report,indent=2)+'\n')
    print(json.dumps({key:report[key] for key in ('passed','CPU_source_pins_verified','CPU_archive','per_architecture')}))
