"""Prepare the bounded CPU-only reconstruction after integer PRNG regressions."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[6]
BASE = ROOT / 'benchmarks/inference_records/performance/e2b_qat_20261017'
PREP = Path(__file__).parent


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(name, value):
    (PREP / name).write_text(json.dumps(value,indent=2)+'\n')


write('prospective_contract_v469.json', dict(
    cost_bound=dict(CPU_threads=2, RAM_GiB=8, wall_seconds=180, GPUs=[],
        input_hash_bytes_under=300*2**20, output_bytes_under=2**20),
    why='Ten captured first divergences share the represented prefix, position, '
        'actual seed and greedy proposal. Native logits differ before sampling. '
        'Cheaper CPU reconstruction can assess seeded-draw sensitivity while '
        'the model comparison awaits its unchanged20GiB Alex startup guard.',
    declared_cohort='All first output differences in CPU463 where both engines '
        'captured the actual final emitted non-bonus draw with the same represented '
        'prefix, absolute position and next one-hot proposal. Other cases excluded explicitly.',
    method='Original raw BF16 logits are converted to FP32, divided by actual GPU '
        'temperature and masked at the identical rejected one-hot proposal. Reconstruct '
        'the pinned ten-round Philox and flipped Gumbel draw at actual seed/position. '
        'No new random draw is made by an acting model; all computation is CPU-only.',
    gate='Report every selected draw. Require unfiltered residual Gumbel argmax to '
        'match actual sampled IDs in both CPU FP32 and FP64 log evaluations; require '
        'winning original target mass above the entire1-top_p removal budget. '
        'Write mismatch records before exiting nonzero. Do not relax any model/quality gate.',
    limits='No processed logits/GPU top-p masks were captured. Additional bias/penalty/ '
        'reasoning transforms are inferred inactive from original default parameters '
        'and source. CPU transcendental functions are not a GPU bitwise proof. '
        'Matching tokens supports upstream-logit sensitivity but locates no kernel '
        'and gives no quality, MFU, power/bandwidth or performance qualification.'))
write('CPU_regression_v469.json', dict(passed=True,exit_code=0,
    command='uv run --no-project --with pytest --python benchmarks/.venv/bin/python python -m pytest -q benchmarks/training_perf/test_inference_adk_qat_sampling_replay.py',
    stdout='6 passed in 0.19s', scope='Three official Philox integer vectors, signed seed/high counters, exact folded uniforms, position-keyed finite draws.'))
write('primary_sources_v469.json', dict(
    integer_vectors='https://raw.githubusercontent.com/DEShawResearch/random123/main/tests/kat_vectors',
    randint_documentation='https://triton-lang.org/main/python-api/generated/triton.language.randint.html',
    current_upstream_source='https://raw.githubusercontent.com/triton-lang/triton/main/python/triton/language/random.py',
    runtime_authority='native_random.py and native_sampler.py extracted from the exact pinned image; current web source is corroboration, not an installed-version substitute.',
    source_observations=['Default Philox round count10 and seed/counter split match the official integer vectors.',
        'Sampler.apply_sampling_params first allocates FP32 logits before temperature and top-p.',
        'Pinned gumbel uses nested position-keyed randint and flipped-log1p FP32-uniform Gumbel noise.',
        'Pinned one-hot non-bonus rejection masks the rejected draft token and does not divide temperature again.']))
paths = [ROOT/'benchmarks/training_perf'/n for n in ('inference_adk_qat_sampling_replay.py',
    'test_inference_adk_qat_sampling_replay.py','inference_adk_qat_sampling_replay_cpu.py','gpu_queue.py')]
paths += [p for p in PREP.iterdir() if p.suffix in ('.py','.json') and p.name not in
    ('CPU_job_v470.json','queue_admission_v470.json','resource_admission_v470.json','enqueue_v470.json')]
paths += [BASE/'preparation/query5_small_batch_v451'/n for n in ('native_gumbel.py',
    'native_states.py','native_rejection_sampler.py','native_rejection_sampler_utils.py')]
paths += [BASE/'preparation/native_sampling_v460'/n for n in ('A_spec_v461.json','B_spec_v462.json')]
paths += [BASE/'runs_native_sampling_CPU_v463/worker/results/comparison.json']
pins = {str(p):sha(p) for p in paths}
job = dict(label='e2b-QAT-native-sampling-replay-CPU-v470',kind='cpu',gpus=[],cpu_threads=2,
    worker_threads=2,max_ram_gib=8,timeout_seconds=180,
    command=[str(ROOT/'benchmarks/.venv/bin/python'),
        str(ROOT/'benchmarks/training_perf/inference_adk_qat_sampling_replay_cpu.py'),
        '--output','{output}/results'],source_sha256=pins,
    decision='CPU-only semantic reconstruction of independently verified native first '
        'divergent draws using same prefixes/seeds/positions/one-hot proposals and raw '
        'BF16 logits. Six PRNG regressions including three official KAT vectors pass. '
        '2CPU/8GiB/180s, under300MiB input hashing/1MiB output; no CUDA, new inference, '
        'sampler/model change or performance/quality claim. Preserve any mismatch.')
write('CPU_job_v470.json',job)
r=subprocess.run([str(ROOT/'benchmarks/.venv/bin/python'),str(ROOT/'benchmarks/training_perf/gpu_queue.py'),
    'status'],capture_output=True,text=True,check=True)
queue=json.loads(r.stdout);write('queue_admission_v470.json',queue)
write('resource_admission_v470.json',dict(utc=datetime.now(timezone.utc).isoformat(),
    Alex_free_GiB=shutil.disk_usage('/alex/gemma_swe_artifacts').free/2**30,
    mem_available=next(s for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:')),
    ports_required=[],source_pins=len(pins),GPU_use=False))
print(json.dumps(dict(prepared=job['label'],source_pins=len(pins),running=len(queue['running']),pending=len(queue['pending']))))
