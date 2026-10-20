"""Retain the closed setup/acceptance CPU jobs, including their original failures."""
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[5]
BASE = Path(__file__).resolve().parents[1]


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def retain(label, name, extras=()):
    job = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs' / label
    receipt = json.loads((job / 'receipt.json').read_text())
    recipe = json.loads((job / 'job.json').read_text())
    assert not receipt['timed_out']
    snapshots = job / 'sources'
    assert set(recipe['source_sha256'].values()) <= {p.name for p in snapshots.iterdir()}
    for path in snapshots.iterdir(): assert sha(path) == path.name
    target = BASE / name; target.mkdir(exist_ok=True)
    files = []
    pairs = [(p, p.relative_to(job)) for p in job.rglob('*') if p.is_file()]
    pairs += [(Path(source), Path(destination)) for source, destination in extras]
    for source, relative in pairs:
        assert source.stat().st_size <= 32 * 2**20, source
        output = target / relative; output.parent.mkdir(parents=True, exist_ok=True)
        digest = sha(source)
        if output.exists(): assert sha(output) == digest
        else: shutil.copyfile(source, output)
        assert sha(output) == digest
        files.append(dict(path=str(relative), bytes=output.stat().st_size, sha256=digest))
    manifest = target / 'retention_manifest.json'
    assert not manifest.exists()
    manifest.write_text(json.dumps(dict(label=label, receipt=receipt, files=files,
        source_snapshots_verified=True, original_runtime_preserved=True), indent=2) + '\n')
    return dict(name=name, files=len(files), bytes=sum(r['bytes'] for r in files), exit_code=receipt['exit_code'])


if __name__ == '__main__':
    jobs = [
        ('adk-e2b-qat-setup16-restored-closure-CPU-20261019-v478', 'runs_setup16_closure_CPU_v478'),
        ('e2b-setup16-supply-CPU-20261019-v480', 'runs_setup_supply_CPU_v480'),
        ('e2b-MTP4-acceptance-CPU-20261019-v481', 'runs_MTP_acceptance_CPU_v481'),
        ('e2b-setup16-supply-CPU-20261019-v482', 'runs_setup_supply_CPU_v482'),
        ('e2b-MTP4-acceptance-CPU-20261019-v483', 'runs_MTP_acceptance_CPU_v483')]
    reports = [retain(*job) for job in jobs]
    work = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/setup_stage_witness_v485')
    extras = [(str(p), 'runtime_metadata/' + str(p.relative_to(work)))
        for p in [work / 'witness.json', *[work / f'child{i}' / name
            for i in range(2) for name in ('result.json', 'setup.log')]]]
    reports.append(retain('e2b-loaded-setup-observer-CPU-v485', 'runs_setup_stage_witness_CPU_v485', extras))
    target = BASE / 'preparation/loaded_setup_profile_v484/closed_CPU_retention_v490.json'
    assert not target.exists()
    target.write_text(json.dumps(dict(reports=reports), indent=2) + '\n')
    print(json.dumps(reports))
