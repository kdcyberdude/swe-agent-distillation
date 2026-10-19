"""Prepare the serial model pair only after independent operation/installer gates."""
from pathlib import Path
import datetime
import hashlib
import json
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[6]
BASE = ROOT / 'benchmarks/inference_records/performance/e2b_qat_20261017'
PREP = Path(__file__).parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(name, value):
    (PREP / name).write_text(json.dumps(value, indent=2) + '\n')


assert json.loads((PREP / 'CPU_installer_preflight_v455_pass.json').read_text())['exit_code'] == 0
op = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs/e2b-QAT-q5-small-batch-closure-CPU-v454/worker/results/audit.json'
audit = json.loads(op.read_text())
assert audit['passed'] and audit['shortlisted_for_model_witness'] == ['query5_native_split2']
write('operation_closed_v454.json', audit)
contract = dict(cost_bound=dict(engines=2, each_GPU=[0], each_CPU=4, each_host_GiB=24,
    each_GPU_MiB=30720, each_queue_seconds=420, each_container_seconds=380, min_Alex_free_GiB=20),
    why='Fresh FP64 CPU454 checks9,830,400values and all timings. Only retained split2 passes1.10x at24contexts; M32 regresses. Need real model selection before capture, unchanged outputs and complete phase/generation cost.',
    protocol='Two serial fresh engines: native456 then static split2457 only5090/24context/full120q5/global512/BF16/NHD16. Same original target/assistant/QAT/BF16/MTP4 standard verifier, seed42, maxlen32768/P8192/count24/graph sizes. Cold1token warmup, saved same-sampling128token primer, then3x128token .2/.95/seed42/ignore_eos phases.120replies/engine. No runtime toggles of captured graphs.',
    gates='Within each engine all3post-primer arrays match; across engines all matched post-primer arrays/length/stop/cache/input exact. Actual candidate selected before capture, full target/draft graph flags and static source guards;24 disjoint nearfull private prefixes. Independent CPU closure required.',
    comparison='Three generation wall times and disjoint full-batch target/head/proposer CUDA spans; clone frame excluded. One serial pair is diagnostic without six-GPU/sustained/causal qualification. Retain failures; no serving policy or quality-margin change.',
    next_gate='A clean model witness only admits a broader serving/quality proposal; no ADK, >50percent milestone, energy/bandwidth or zero-loss quality qualification.')
write('model_prospective_contract_v455.json', contract)
old = json.loads((BASE / 'preparation/mtp_phase_v442/sm120_spec_v449.json').read_text())
paths = list(old['source_sha256'])
paths += [str(PREP / name) for name in ('operation_closed_v454.json', 'CPU_policy_regression_v455.json',
    'CPU_installer_preflight_v455_pass.json', 'preflight_model_v455.py', 'model_prospective_contract_v455.json',
    'prepare_models_v455.py')]
paths += [str(ROOT / 'benchmarks/training_perf' / name) for name in (
    'inference_adk_qat_query5_small_policy.py', 'test_inference_adk_qat_query5_small_policy.py',
    'inference_adk_qat_mtp_small_batch_worker.py', 'inference_adk_qat_mtp_small_batch_phase.py',
    'inference_adk_qat_query5_segments.py')]
pins = {path: sha(path) for path in paths}
for version, variant, entry in ((456, 'native', 'inference_adk_qat_mtp_phase.py'),
                               (457, 'split2', 'inference_adk_qat_mtp_small_batch_phase.py')):
    spec = dict(old, work=f'/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/query5_small_model_{variant}_v{version}/work',
        container=f'e2b-qat-q5-small-model-{variant}-v{version}', source_sha256=pins)
    name = f'{variant}_spec_v{version}.json'
    write(name, spec)
    job = dict(label=f'e2b-QAT-q5-small-model-{variant}-v{version}', kind='diagnostic', gpus=[0],
        cpu_threads=4, worker_threads=4, max_ram_gib=24, max_gpu_memory_mib={'0':30720}, timeout_seconds=420,
        command=[str(ROOT / 'benchmarks/.venv/bin/python'), str(ROOT / 'benchmarks/training_perf' / entry),
                 '--spec', str(PREP / name), '--output', '{output}/results'],
        source_sha256={**pins, str(PREP / name):sha(PREP / name)},
        decision=f'Fresh {variant} near32K24-private-context model graph witness in declared serial native/split2 pair. CPU454 passes all FP64 gates and1.41x24-context operation threshold. Static policy before capture; unchanged QAT/BF16/MTP4 verifier/sampling/capacity;120replies plus physical/phase evidence.4CPU/24GiB/30GiB GPU/420s/20GiB Alex. No ADK/policy/MFU/quality/energy promotion.')
    write(f'{variant}_job_v{version}.json', job)
status = subprocess.run([str(ROOT / 'benchmarks/.venv/bin/python'),
    str(ROOT / 'benchmarks/training_perf/gpu_queue.py'), 'status'], capture_output=True, text=True, check=True)
write('queue_before_models_v456_v457.json', json.loads(status.stdout))
free = shutil.disk_usage('/alex/gemma_swe_artifacts').free / 2**30
assert free >= 20
write('model_resource_admission_v455.json', dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    Alex_free_GiB=free, mem_available=next(x for x in Path('/proc/meminfo').read_text().splitlines()
    if x.startswith('MemAvailable:')), ports_required=[], network='none'))
print(json.dumps(dict(prepared=['native456','split2457'], source_pins=len(pins)+1, Alex_free_GiB=free)))
