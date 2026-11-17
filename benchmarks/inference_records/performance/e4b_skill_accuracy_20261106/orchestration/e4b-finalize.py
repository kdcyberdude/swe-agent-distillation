from pathlib import Path
import datetime as dt
import hashlib
import json
import shutil
import subprocess
import sys
import zipfile

ROOT = Path('/home/kd/.codex/worktrees/agentic-inference-speed/gemma_swe')
STATE = Path('/alex/gemma_swe_artifacts/e4b_skill_accuracy_20261106')
DEST = ROOT / 'benchmarks/inference_records/performance/e4b_skill_accuracy_20261106'

def read(path):
    return json.loads(path.read_text())

def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + '\n')

def copy(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    assert hashlib.sha256(source.read_bytes()).digest() == hashlib.sha256(target.read_bytes()).digest()

def command(args):
    result = subprocess.run(args, cwd=ROOT, capture_output=True, text=True, timeout=45)
    return dict(returncode=result.returncode, stdout=result.stdout, stderr=result.stderr)

log = read(STATE / 'experiment-log.yaml')
assert read(STATE / 'final-decision.json')['decision'] == 'keep'
assert log['confirmation']['status'] == 'complete'
assert log['run_state']['pending_waits'] == []
names = set(log['baseline']['runs'])
names.update(x['run'] for x in log['confirmation']['samples'])
names.update(Path(x['run']).name for x in log['attribution_runs'])
for experiment in log['experiments']:
    names.update(x['run'] for x in experiment['samples'])
    names.update(x['run'] for x in experiment.get('measurement_errors', []))
assert len(names) == 18
assert sum(len(read(STATE / name / 'cohort.json')) for name in names) == 1356

# Read-only ownership audit. Other workstation workloads are left untouched.
own_processes = []
for entry in Path('/proc').iterdir():
    if not entry.name.isdecimal():
        continue
    try:
        argv = (entry / 'cmdline').read_bytes().decode(errors='replace').split('\0')
    except (FileNotFoundError, PermissionError, ProcessLookupError):
        continue
    if not argv or 'python' not in Path(argv[0]).name:
        continue
    controller = any(arg in ['/tmp/e4b-skills-run.py', '/tmp/e4b-queue-repeat.py', '/tmp/e4b-adopt.py', '/tmp/e4b-confirm.py'] for arg in argv)
    driver = any(arg.endswith('/official_adk/single_gpu.py') or arg.endswith('/official_adk/skill_accuracy.py') for arg in argv) and any(str(STATE) in arg for arg in argv)
    if controller or driver:
        own_processes.append(dict(pid=int(entry.name), argv=argv))
docker = command(['docker', 'ps', '--format', '{{.Label "gemma_eval_campaign"}}\t{{.Names}}'])
assert docker['returncode'] == 0, docker
own_containers = [line for line in docker['stdout'].splitlines() if line.split('\t')[0] in names]
queue = command([sys.executable, str(ROOT / 'benchmarks/training_perf/gpu_queue.py'), 'status'])
assert queue['returncode'] == 0, queue
write(STATE / 'analysis/queue_at_finalization.json', queue)
gpu = command(['nvidia-smi', '-i', 'GPU-1738707b-dfa6-96df-839a-a291d4272011', '--query-compute-apps=pid,process_name,used_memory', '--format=csv,noheader'])
assert gpu['returncode'] == 0, gpu
resources = dict(checked_at=dt.datetime.now(dt.timezone.utc).isoformat(), owned_processes=own_processes,
                 owned_containers=own_containers, allowed_gpu_compute_snapshot=gpu,
                 interpretation='Only this campaign ownership is checked for completion; no unrelated job was stopped.',
                 artifact_disk=dict(zip(['total', 'used', 'free'], shutil.disk_usage(STATE))),
                 model_experiment_seconds=log['run_state']['active_seconds'])
write(STATE / 'analysis/final-resources.json', resources)
assert not own_processes and not own_containers, resources

# Verify the tested deliverable, rather than rebuilding a new submission.
profile = ROOT / 'benchmarks/official_adk/profiles/e4b-skills'
release = read(profile / 'release.json')
frozen = read(STATE / 'freeze.json')
assert release['source_files_sha256'] == frozen['files_sha256']
for relative, digest in frozen['files_sha256'].items():
    assert hashlib.sha256((profile / 'validated-workflow' / relative).read_bytes()).hexdigest() == digest
archive = ROOT / release['evaluated_archive']
assert hashlib.sha256(archive.read_bytes()).hexdigest() == release['evaluated_archive_sha256']
with zipfile.ZipFile(archive) as bundle:
    assert bundle.testzip() is None
    assert sorted(bundle.namelist()) == release['archive_members']
    assert all(not Path(name).is_absolute() and '..' not in Path(name).parts for name in bundle.namelist())
write(STATE / 'analysis/final-deliverable-integrity.json', dict(source_commit=log['best']['source_commit'],
      frozen_source_files_verified=True, archive_sha256=release['evaluated_archive_sha256'],
      archive_members=release['archive_members'], cpu_checks_previously_passed=93,
      subsequent_changes='Byte-identical tested profile assets, reports and retained evidence only.'))

formatter = command([sys.executable, '/tmp/e4b-make-report.py'])
write(STATE / 'logs/report-generation.json', formatter)
assert formatter['returncode'] == 0, formatter
accounting = read(STATE / 'analysis/report-data.json')['run_accounting']
assert accounting['model_runs'] == 18 and accounting['task_attempts'] == 1356
assert accounting['outcome_counts'] == dict(kept=1, reverted=1, inconclusive=3, error=1, not_selected=0, censored=0, deferred=0)
assert log['run_state']['active_seconds'] < 4 * 3600

now = dt.datetime.now(dt.timezone.utc).isoformat()
log['phase'] = 'complete'
log['run_state'].update(status='complete', pending_waits=[], finished_at=now)
log['finished_at'] = now
log['final_checkpoint'] = dict(checkpoint='CP-5', recorded_at=now, disposition='Leave local committed branch for user review; no publication requested.',
    authority='Complete the human-authorized bounded E4B harness and accuracy work; no further model experiments or new approval flow.',
    report='docs/optimize/e4b-category-skills-report.md', accounting=accounting,
    confirmation='Frozen workflow passed the predeclared paired development and held-out rule.',
    evidence_policy='Preserve all inputs, failures, scratch decisions and inference records under repository instructions.')
write(STATE / 'experiment-log.yaml', log)
digest = STATE / 'strategy-digest.md'
text = digest.read_text()
text = text.replace('Candidates remain unpromoted until repeated development and frozen held-out confirmation.',
    'Development selection is closed. The following entries preserve the decisions made before holdout. Final confirmation and disposition are recorded separately in final-decision.json and the final report.')
text = text.replace('Next: test bounded native file tools, then category skills, sampling and feedback rewrites. Keep scoring, split, model, context and host compaction fixed.',
    'Selection closed after six configurations. No held-out trajectories or outcomes were used to propose or rewrite a candidate. No further experiment is queued.')
digest.write_text(text)

# Keep our orchestration sources and hashes. The external decision tool remains
# on the artifact disk; Git keeps its existing exact version/hash receipt.
for name in ['e4b-make-report.py', 'e4b-finalize.py', 'e4b-skills-retain-closed.py']:
    copy(Path('/tmp') / name, STATE / 'orchestration' / name)
hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (STATE / 'orchestration').iterdir() if p.is_file() and p.name != 'sha256.json'}
write(STATE / 'orchestration/sha256.json', hashes)
for path in STATE.iterdir():
    if path.is_file() and path.suffix in ['.json', '.yaml', '.md']:
        copy(path, DEST / path.name)
for directory in ['analysis', 'logs', 'orchestration']:
    for path in (STATE / directory).iterdir():
        if not path.is_file() or path.name == 'decide.mjs':
            continue
        # Existing flattened analysis receipt names stay compatible.
        target = DEST / path.name if directory == 'analysis' else DEST / directory / path.name
        copy(path, target)
for name in sorted(names):
    for receipt in ['queue_at_completion.json', 'controller_recovery.json']:
        path = STATE / name / receipt
        if path.exists():
            copy(path, ROOT / 'benchmarks/inference_records' / name / receipt)
write(DEST / 'final-export.json', dict(recorded_at=now, run_names=sorted(names),
      archive_sha256=release['evaluated_archive_sha256'], source_commit=log['best']['source_commit'],
      decision_tool_policy='External decide.mjs retained on Alex; exact hash/version receipt exported.',
      no_model_runs_started_during_finalization=True, accounting=accounting))
print(json.dumps(dict(phase=log['phase'], model_runs=len(names), task_attempts=1356,
                     outcome_counts=accounting['outcome_counts'], owned_workers_remaining=0,
                     archive_sha256=release['evaluated_archive_sha256'])))
