"""Retain both terminal MTP position witnesses, including partial failures."""
import hashlib
import json
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
BASE = HERE.parent
PREP = HERE/'mtp_committed_positions_v255'
QUEUE = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def copy(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        assert sha(source) == sha(target)
    else:
        shutil.copyfile(source, target)
        assert sha(source) == sha(target)


if __name__ == '__main__':
    rows = []
    for arch in ('sm120', 'sm89'):
        manifest = read(PREP/f'{arch}_job.json')
        job = QUEUE/manifest['label']
        receipt, launch = read(job/'receipt.json'), read(job/'launch.json')
        assert manifest['source_sha256'] == launch['source_sha256']
        record = BASE/f'runs_MTP_committed_positions_{arch}_v255'
        record.mkdir(exist_ok=True)
        for name in ('job.json', 'launch.json', 'receipt.json', 'log.txt'):
            copy(job/name, record/name)
        for directory, name in ((job/'sources', 'source_snapshots'), (job/'worker', 'worker')):
            for path in directory.rglob('*'):
                if path.is_file():
                    copy(path, record/name/path.relative_to(directory))
        for path, digest in manifest['source_sha256'].items():
            assert sha(job/'sources'/digest) == digest and sha(Path(path)) == digest
        spec = read(PREP/f'{arch}_spec.json')
        output = Path(spec['work'])/'results'
        raw = []
        for path in output.rglob('*'):
            if not path.is_file():
                continue
            if path.is_relative_to(output/'step_work'):
                raw.append(dict(path=str(path), bytes=path.stat().st_size, sha256=sha(path),
                    retained_on_artifact_disk=True))
            else:
                copy(path, record/'outputs'/path.relative_to(output))
        result = read(output/'results.json') if (output/'results.json').exists() else {}
        passed = receipt['exit_code'] == 0 and not receipt['timed_out']
        passed = passed and result.get('passed', False) and result.get('committed_positions_qualified', False)
        if passed:
            assert result['reconciliation']['completed_requests'] == 5
            assert len(raw) == 1 and raw[0]['sha256'] == result['retained_ledger']['raw_sha256']
        row = dict(architecture=arch, committed_positions_qualified=bool(passed),
            exit_code=receipt['exit_code'], timed_out=receipt['timed_out'],
            whole_job_seconds=receipt['wall_seconds'], source_pins_verified=len(manifest['source_sha256']),
            raw_ledgers=raw, reconciliation=result.get('reconciliation'),
            native_runtime=result.get('runtime'), responses=result.get('responses'),
            task_quality_qualified=False, useful_MFU_qualified=False,
            scope='Terminal receipt and all queue/source/worker/response bytes retained. Raw preallocated '
                'ledgers remain intact on artifact disk; byte-exact active steps retained in outputs. '
                'Committed target accounting only, without task-quality or performance promotion.')
        copy(Path(__file__), record/'closure_source.py')
        with (record/'closed_audit.json').open('x') as stream:
            stream.write(json.dumps(row, indent=2)+'\n')
        rows.append(row)
    with (PREP/'closed_audit.json').open('x') as stream:
        stream.write(json.dumps(dict(committed_positions_qualified=all(row['committed_positions_qualified'] for row in rows),
            per_architecture=rows), indent=2)+'\n')
    print(json.dumps([dict(architecture=row['architecture'], passed=row['committed_positions_qualified'],
        reconciliation=row['reconciliation']) for row in rows], indent=2))
