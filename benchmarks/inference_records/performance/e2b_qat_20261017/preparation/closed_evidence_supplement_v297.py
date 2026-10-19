"""Mirror the newly closed V289 diagnostic after the earlier V294 snapshot."""
import hashlib
import json
from pathlib import Path
import resource
import shutil

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
ROOT = HERE.parents[4]
DEST = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/closed_mtp4_diagnostic_evidence_v297')


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


if __name__ == '__main__':
    resource.setrlimit(resource.RLIMIT_AS,(256*2**20,256*2**20))
    report = HERE/'mtp4_uni_w480_m120_v281/invalid_ledger_audit_v288.json'
    closed = json.loads(report.read_text())
    assert not closed['step_work_valid'] and not closed['performance_claim_qualified']
    directories = [BASE/'runs_MTP4_invalid_ledger_closure_CPU_v289',
        BASE/'runs_mtp4_uni_v281'/Path(closed['run']).name]
    assert all(d.is_dir() for d in directories)
    sources = [p for d in directories for p in d.rglob('*') if p.is_file()]
    sources += [Path(__file__),report,BASE/'README.md',HERE/'close_invalid_mtp4_cpu_v295.py',
        HERE/'mtp4_M32_composition_source_v296.py',HERE/'mtp4_M32_composition_source_v296.json',
        HERE/'mtp4_uni_w480_m120_v281/README.md',HERE/'mtp4_mem95_uni_w480_m120_v291/README.md']
    sources = sorted(set(sources))
    assert sum(p.stat().st_size for p in sources) < 64*2**20
    DEST.mkdir(exist_ok=False)
    rows = []
    for source in sources:
        target = DEST/source.relative_to(ROOT)
        target.parent.mkdir(parents=True,exist_ok=True)
        digest = sha(source)
        shutil.copyfile(source,target)
        assert target.stat().st_size == source.stat().st_size and sha(target) == digest
        rows.append(dict(source=str(source),copy=str(target),bytes=source.stat().st_size,sha256=digest))
    manifest = DEST/'manifest.json'
    manifest.write_text(json.dumps(dict(files=rows,
        scope='Closed invalid-ledger diagnostic, native log, source snapshots and context/retention indexes. No raw runtime MAP, hardware database, model weights, reference/oracle tensors, cache or credentials selected. V294 and originals preserved.'),indent=2)+'\n')
    result = dict(passed=True,files=len(rows),bytes=sum(r['bytes'] for r in rows),
        destination=str(DEST),manifest_sha256=sha(manifest),original_step_work_valid=False)
    with (HERE/'closed_evidence_supplement_v297.json').open('x') as stream:
        stream.write(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))
