"""Verify and retain the terminal CPU470 reconstruction and original metadata."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[6]
BASE = ROOT / 'benchmarks/inference_records/performance/e2b_qat_20261017'
PREP = Path(__file__).parent
JOB = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs/e2b-QAT-native-sampling-replay-CPU-v470'
DEST = BASE / 'runs_native_sampling_replay_CPU_v470'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, data):
    path.write_text(json.dumps(data,indent=2)+'\n')


receipt = json.loads((JOB/'receipt.json').read_text())
assert receipt['exit_code'] == 0 and not receipt['timed_out']
job = json.loads((JOB/'job.json').read_text())
for path, digest in job['source_sha256'].items():
    assert sha(Path(path)) == sha(JOB/'sources'/digest) == digest
report = json.loads((JOB/'worker/results/replay.json').read_text())
assert report['semantic_draws_reproduced'] and report['matched_prefix_cases'] == 10 and report['draws'] == 20
assert sum(r['bytes'] for r in report['inputs']) < 300 * 2**20
assert (JOB/'worker/results/replay.json').stat().st_size < 2**20
original_metadata = []
for label,version in (('A',461),('B',462)):
    spec = json.loads((BASE/f'preparation/native_sampling_v460/{label}_spec_v{version}.json').read_text())
    archive = BASE/f'runs_native_sampling_{label}_v{version}'
    manifest = json.loads((archive/'retention_manifest.json').read_text())
    record = next(r for r in manifest['files'] if r['path'] == 'worker_generated/phases.json')
    live = Path(spec['work'])/'results/phases.json'
    assert sha(live) == sha(archive/record['path']) == record['sha256']
    observed = json.loads(live.read_text())[2]['responses']
    for case in report['cases']:
        assert observed[case['case_index']]['output_token_ids'][case['first_difference']] == case['rows'][label]['actual']
    original_metadata.append(dict(label=label, phases_sha256=record['sha256']))
files = []
for source in sorted(JOB.rglob('*')):
    if not source.is_file():
        continue
    assert source.stat().st_size < 32 * 2**20, source
    target = DEST/source.relative_to(JOB)
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():
        assert sha(target) == sha(source)
    else:
        shutil.copy2(source,target)
    digest = sha(source)
    assert sha(target) == digest
    files.append(dict(path=str(target.relative_to(DEST)),sha256=digest,bytes=target.stat().st_size))
write(DEST/'retention_manifest.json',dict(files=files,original_job=str(JOB),
    original_full_tensors_preserved_on_Alex=True,original_metadata_verified=original_metadata))
paths = [p for p in DEST.rglob('*') if p.is_file()] + [p for p in PREP.iterdir() if p.is_file()]
paths += [ROOT/'benchmarks/training_perf'/n for n in ('inference_adk_qat_sampling_replay.py',
    'test_inference_adk_qat_sampling_replay.py','inference_adk_qat_sampling_replay_cpu.py')]
ignored = subprocess.run(['git','check-ignore','--stdin'],input='\n'.join(map(str,paths))+'\n',
    capture_output=True,text=True)
assert ignored.returncode == 1 and not ignored.stdout,ignored.stdout
status = subprocess.run([str(ROOT/'benchmarks/.venv/bin/python'),str(ROOT/'benchmarks/training_perf/gpu_queue.py'),
    'status'],capture_output=True,text=True,check=True)
queue = json.loads(status.stdout);write(PREP/'queue_completion_v471.json',queue)
rows = [r for c in report['cases'] for r in c['rows'].values()]
summary = dict(utc=datetime.now(timezone.utc).isoformat(),passed=True,
    CPU_receipt=receipt,source_pins_verified=len(job['source_sha256']),
    cases=report['matched_prefix_cases'],draws_reproduced=report['draws'],
    min_winner_original_target_mass=min(r['winner_original_target_mass'] for r in rows),
    residual_Gumbel_gap_range=[min(r['unfiltered_residual_Gumbel_score_gap'] for r in rows),
                              max(r['unfiltered_residual_Gumbel_score_gap'] for r in rows)],
    archived_files=len(files),archived_bytes=sum(f['bytes'] for f in files),
    original_phase_metadata_verified=original_metadata,Git_visible=True,
    prior_goal_turn='progress: closed CPU463 source/240reply/logit audit and added tested shared-model graph controls.',
    this_turn='progress: exact source extraction, six PRNG regressions and terminal CPU470 reconstruction of20actual divergent draws.',
    GPU_admission=dict(Alex_free_GiB=shutil.disk_usage('/alex/gemma_swe_artifacts').free/2**30,
        startup_guard_GiB=20,shared_graph467_enqueued=False,
        full_ADK_placement_exception='pending; not implied by automatic continuation'),
    scope=report['scope'])
write(PREP/'closure_v471.json',summary)
print(json.dumps({k:v for k,v in summary.items() if k not in ('scope','CPU_receipt','original_phase_metadata_verified')}))
