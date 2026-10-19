"""Retain failed native startup and its exact queued sources without performance claims."""
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

ROOT = Path(__file__).resolve().parents[5]
BASE = Path(__file__).resolve().parents[1]
PREP = BASE/'preparation/native_prefill32768_mem98_fd_v541'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    if path.exists():
        assert read(path) == value
        return
    with path.open('x') as stream:
        stream.write(json.dumps(value, indent=2)+'\n')


def retain(source, target):
    if not target.exists():
        shutil.copyfile(source, target)
    assert sha(target) == sha(source)


if __name__ == '__main__':
    assert not (PREP/'closed_startup_failure_v549.json').exists()
    spec, manifest = read(PREP/'run_spec.json'), read(PREP/'job.json')
    job = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/manifest['label']
    assert read(job/'job.json') == manifest
    receipt = read(job/'receipt.json')
    assert receipt['exit_code'] == 1 and not receipt['timed_out']
    assert not (job/'worker/measurement.json').exists()
    runs = list((Path(spec['prepared'])/'runs').iterdir()); assert len(runs) == 1
    run = runs[0]
    attempts = list((run/'prior_attempts').glob('*/*'))+list((run/'episodes').glob('*'))
    assert not attempts and not (run/'step_work').exists()
    record = BASE/'runs_native_prefill32768_mem98_fd_v541'/run.name
    record.mkdir(parents=True,exist_ok=True)
    for name in ['job.json','launch.json','receipt.json','log.txt','descriptor_admission.json']:
        retain(job/name,record/name)
    source_map = manifest['source_sha256']; (record/'source_snapshots').mkdir(exist_ok=True)
    for source,digest in source_map.items():
        frozen = job/'sources'/digest
        assert sha(frozen) == digest
        target = record/'source_snapshots'/digest
        retain(frozen,target)
    write(record/'source_manifest.json',source_map)
    runtime = record/'startup'; runtime.mkdir(exist_ok=True)
    for name in ['config.json','server_config.json','server.log','vllm_native.log']:
        retain(run/name,runtime/name)
    archive = run/'submission.zip'; prepared_archive=PREP/'prepared_sources/submission.zip'
    with zipfile.ZipFile(archive) as a, zipfile.ZipFile(prepared_archive) as b:
        assert set(a.namelist()) == set(b.namelist()) == {'agent.yaml','eval_config.yaml','prompts/system.md'}
        assert all(a.read(name) == b.read(name) for name in a.namelist())
    retain(archive,runtime/'submission_archive.zip')
    (record/'.gitignore').write_text('# Retain this exact small generated actor source archive.\n!startup/submission_archive.zip\n')
    write(record/'submission_archive_identity.json',dict(source=str(archive),sha256=sha(archive),
        bytes=archive.stat().st_size,prepared_archive=str(prepared_archive),
        prepared_archive_sha256=sha(prepared_archive),archive_members_byte_identical=True,
        scope='Generated ZIP metadata differs; all three source member names and bytes match. Both archive identities are preserved.'))
    hardware = {}
    for path in sorted((job/'worker').rglob('*')):
        if not path.is_file(): continue
        relative=path.relative_to(job/'worker')
        hardware[str(path)]=dict(bytes=path.stat().st_size,sha256=sha(path))
        if path.suffix in ['.json','.log']:
            target=record/'worker'/relative; target.parent.mkdir(parents=True,exist_ok=True)
            retain(path,target)
    write(record/'runtime_artifact_manifest.json',hardware)
    native=runtime/'vllm_native.log'
    failures=[line for line in native.read_text().splitlines()
        if 'ValueError: Free memory on device cuda:' in line and 'less than desired GPU memory utilization' in line]
    assert failures and any('cuda:5' in line for line in failures) and any('cuda:0' in line for line in failures)
    assert all('(0.98,' in line for line in failures)
    descriptor=read(record/'descriptor_admission.json')
    assert descriptor['actor_lanes']==768 and descriptor['soft_limit']==4096
    assert descriptor['before'][1]==descriptor['after'][1]
    cpu=read(PREP/'closure_job_v544.json')
    assert not (ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/cpu['label']).exists()
    result=dict(startup_failed=True,reason='Original native startup free-memory guard rejected memory fraction0.98 on5090ranks0and5.',
        native_failure_lines=failures,run=str(run),record=str(record),GPU_receipt=receipt,
        queued_source_pins_verified=len(source_map),unique_source_snapshots=len(set(source_map.values())),
        runtime_artifact_manifest_entries=len(hardware),retained_actor_attempts=0,
        original_native_memory_guard_preserved=True,descriptor_admission_passed=True,
        positive_CPU_audit_not_enqueued=True,valid_short_screen=False,
        metrics=dict(useful_MFU_pct=None,prefill_tokens_s=None,generation_tokens_s=None,
            board_W=None,board_J=None,DRAM_read_GB_s=None,DRAM_write_GB_s=None),
        paired_quality_passed=False,sustained_600seconds=False,
        archive_sha256={str(p):sha(p) for p in record.rglob('*') if p.is_file()},
        audit_source_sha256=sha(Path(__file__)),
        scope='No inference measurement or actor attempt was reached. All original startup/CLI logs, '
            'job/spec inputs and973queued source pins are retained byte-exact. Idle hardware-admission '
            'artifacts stay on Alex with hashes and small reports retained; they earn no inference '
            'MFU or power/bandwidth result. Weights, caches and runtime workspaces are not copied. '
            'No native guard, precision, verifier, task or quality policy is relaxed.')
    write(PREP/'closed_startup_failure_v549.json',result)
    print(json.dumps({k:result[k] for k in ['startup_failed','queued_source_pins_verified',
        'unique_source_snapshots','runtime_artifact_manifest_entries','retained_actor_attempts','valid_short_screen']}))
