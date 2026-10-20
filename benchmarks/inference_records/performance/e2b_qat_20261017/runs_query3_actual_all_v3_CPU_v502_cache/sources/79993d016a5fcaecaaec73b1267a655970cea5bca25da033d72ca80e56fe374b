"""Retain both terminal MTP4 witnesses and freshly reconcile their active ledgers."""
import hashlib
import json
from pathlib import Path
import resource
import shutil
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
BASE = HERE.parent
PREP = HERE/'mtp4_native_v279'
QUEUE = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'
sys.path.insert(0,str(ROOT/'benchmarks/training_perf'))
from inference_adk_flops import coefficients
from inference_adk_qat_mtp_compatibility import validate_runtime
from inference_adk_qat_spec_witness import reconcile


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def copy(source,target):
    target.parent.mkdir(parents=True,exist_ok=True)
    digest = sha(source)
    if not target.exists():
        shutil.copyfile(source,target)
    assert sha(target) == digest and target.stat().st_size == source.stat().st_size


if __name__ == '__main__':
    resource.setrlimit(resource.RLIMIT_AS,(2*2**30,2*2**30))
    rows = []
    for arch in ('sm120','sm89'):
        manifest = read(PREP/f'{arch}_job.json')
        job = QUEUE/manifest['label']
        receipt,launch = read(job/'receipt.json'),read(job/'launch.json')
        assert manifest['source_sha256'] == launch['source_sha256']
        record = BASE/f'runs_MTP4_committed_positions_{arch}_v279'
        record.mkdir(exist_ok=True)
        for name in ('job.json','launch.json','receipt.json','log.txt'):
            copy(job/name,record/name)
        for directory,name in ((job/'sources','source_snapshots'),(job/'worker','worker')):
            for path in directory.rglob('*'):
                if path.is_file():
                    copy(path,record/name/path.relative_to(directory))
        for path,digest in manifest['source_sha256'].items():
            assert sha(job/'sources'/digest) == digest and sha(Path(path)) == digest
        spec = read(PREP/f'{arch}_spec.json')
        output = Path(spec['work'])/'results'
        raw = []
        for path in output.rglob('*'):
            if not path.is_file():
                continue
            if path.is_relative_to(output/'step_work'):
                raw.append(dict(path=str(path),bytes=path.stat().st_size,sha256=sha(path),retained_on_artifact_disk=True))
            else:
                copy(path,record/'outputs'/path.relative_to(output))
        result = read(output/'results.json') if (output/'results.json').exists() else {}
        passed = receipt['exit_code'] == 0 and not receipt['timed_out']
        passed = passed and result.get('passed',False) and result.get('committed_positions_qualified',False)
        fresh = None
        if passed:
            validate_runtime(result['runtime'],draft_tokens=4)
            assert result['native_runner'] == 'V2' and result['async_scheduling'] and result['enforce_eager']
            assert len(raw) == 1 and raw[0]['sha256'] == result['retained_ledger']['raw_sha256']
            active = record/'outputs/active_step_work'
            paths = list(active.glob('*.jsonl'))
            assert len(paths) == 1 and sha(paths[0]) == result['retained_ledger']['active_sha256']
            with paths[0].open() as stream:
                header = json.loads(next(stream))
            scheduler = ROOT/'benchmarks/training_perf/inference_adk_qat_mtp_scheduler.py'
            committed = ROOT/'benchmarks/training_perf/inference_adk_qat_spec_scheduler.py'
            assert header['speculation'] == 'mtp4' and header['async_scheduling']
            assert header['storage'] == 'preallocated_MAP_SHARED_JSONL'
            assert header['storage_source_sha256'] == sha(ROOT/'benchmarks/training_perf/inference_adk_qat_mmap_scheduler.py')
            assert header['source_sha256'] == sha(scheduler)
            assert header['committed_position_source_sha256'] == sha(committed)
            assert sha(Path(spec['model'])/'config.json') == header['checkpoint_config_sha256']
            fresh = reconcile(active,result['responses'],coefficients(read(Path(spec['model'])/'config.json')))
            assert fresh == result['reconciliation'] and fresh['completed_requests'] == 5
        row = dict(architecture=arch,committed_positions_qualified=bool(passed),exit_code=receipt['exit_code'],
            timed_out=receipt['timed_out'],whole_job_seconds=receipt['wall_seconds'],
            source_pins_verified=len(manifest['source_sha256']),raw_ledgers=raw,
            fresh_reconciliation=fresh,native_runtime=result.get('runtime'),responses=result.get('responses'),
            task_quality_qualified=False,useful_MFU_qualified=False,
            scope='Both terminal outcomes and all queue/source/worker/active/response bytes retained. Raw MAPs remain '
                  'intact on Alex with verified SHA. Actual native MTP4/V2/standard-verifier guards and freshly '
                  'reconciled emitted/cache/cursor/canonical target work only; no graph/DP6, accuracy or performance qualification.')
        copy(Path(__file__),record/'closure_source.py')
        with (record/'closed_audit.json').open('x') as stream:
            stream.write(json.dumps(row,indent=2)+'\n')
        rows.append(row)
    with (PREP/'closed_audit.json').open('x') as stream:
        stream.write(json.dumps(dict(committed_positions_qualified=all(r['committed_positions_qualified'] for r in rows),
            per_architecture=rows),indent=2)+'\n')
    print(json.dumps([dict(architecture=r['architecture'],passed=r['committed_positions_qualified'],
        reconciliation=r['fresh_reconciliation']) for r in rows],indent=2))
