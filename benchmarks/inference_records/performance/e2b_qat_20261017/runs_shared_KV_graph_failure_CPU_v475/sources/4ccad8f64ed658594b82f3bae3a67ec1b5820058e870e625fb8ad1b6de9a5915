"""Prepare, but do not enqueue, the bounded shared-model q5 comparison."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[6]
BASE = ROOT / 'benchmarks/inference_records/performance/e2b_qat_20261017'
PREP = Path(__file__).parent


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(name, value):
    (PREP / name).write_text(json.dumps(value, indent=2) + '\n')


assert json.loads((PREP / 'CPU_regression_v466.json').read_text())['passed']
assert json.loads((PREP / 'CPU_installer_v466.json').read_text())['exit_code'] == 0
operation = BASE / 'preparation/query5_small_batch_v451/operation_closed_v454.json'
assert json.loads(operation.read_text())['passed']
capture = BASE / 'runs_native_sampling_CPU_v463/worker/results/comparison.json'
assert json.loads(capture.read_text())['capture_integrity_passed']
contract = dict(
    cost_bound=dict(engines=1, GPU_indices=[0], CPU_threads=4, host_GiB=24,
        GPU_MiB=30720, queue_seconds=420, container_seconds=380,
        min_Alex_free_GiB=20, max_extra_Torch_graph_reservation_MiB=512),
    why='The static split2 operation passed fresh original FP64 gates and is1.41x '
        'faster at24contexts. Cross-engine token parity fails even for native pairs; '
        'CPU463 finds native raw target logits already differ before the first draw. '
        'One model/cache pool can separate the candidate from fresh-engine variation.',
    protocol='Original QAT/BF16/MTP4 standard verifier, V2/uni/async, maxlen32768, '
        '24private31485-token prompts, P8192, original graph sizes. Capture all native '
        'graphs then alternate FULL120-token/24-request/q5 graphs before real cold '
        'prefix warmup; keep other graph object identities. Cold1token warm, saved '
        'same-sampling128token native primer, native_before, observed split2, native_after. '
        'All hot passes retain temperature0.2/top_p0.95/seed42/ignore_eos/max128.',
    gates='All three post-primer arrays/lengths/stops/cache counts/input must match '
        'exactly. Require actual candidate graph object replay for every uniform '
        '120-token24-request q5 frame, at least one selected Python capture, native '
        'graph restoration, full target/fused draft modes, capacity and disjoint '
        'nearfull physical pages, source snapshots and all120 canonical replies. '
        'Independent CPU closure required; preserve every failure without relaxed gates.',
    memory_limit='The alternate graphs are deliberately omitted from the throwaway '
        'native graph-memory profiling pass. Record actual extra Torch reservation '
        'and reject above512MiB; this is not a total CUDA graph memory estimate. '
        'The original0.8memory utilization and30GiB queue GPU cap remain.',
    limits='A shared model/cache pool removes fresh loading and initial prefix '
        'realization as coupled changes; it does not independently prove all K/V '
        'bytes equal across phases. Native controls bracket the candidate. '
        'Single-card diagnostic timings are observational. No task-quality, '
        'MFU, sustained, energy/bandwidth or serving-policy promotion.',
    placement='All runtime/cache files stay on Alex. No artifact deletion or guard '
        'reduction. Existing full-ADK system-disk exception remains unanswered.')
write('prospective_contract_v466.json', contract)
old = json.loads((BASE / 'preparation/query5_small_batch_v451/native_spec_v456.json').read_text())
paths = list(old['source_sha256'])
paths += [str(ROOT / 'benchmarks/training_perf' / n) for n in (
    'inference_adk_qat_graph_variants.py', 'test_inference_adk_qat_graph_variants.py',
    'inference_adk_qat_mtp_shared_graph_worker.py', 'inference_adk_qat_mtp_shared_graph.py',
    'inference_adk_qat_shared_graph_readout.py', 'test_inference_adk_qat_shared_graph_readout.py',
    'inference_adk_qat_mtp_shared_graph_cpu.py')]
paths += [str(BASE / 'preparation/native_sampling_v460' / n) for n in (
    'native_cudagraph_utils.py', 'CPU_graph_source_capture_v464.json')]
paths += [str(capture)]
paths += [str(PREP / n) for n in ('prepare_v466.py', 'prospective_contract_v466.json',
    'preflight_v466.py', 'CPU_regression_v466.json', 'CPU_installer_v466.json',
    'CPU_readout_regression_v466.json', 'CPU_audit_derivation_v466.json',
    'engine_integrity_v468.py', 'close_v468.py')]
assert all(sha(p) == digest for p, digest in old['source_sha256'].items())
pins = {p:sha(p) for p in paths}
spec = dict(old, work='/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/shared_KV_graph_v467/work',
    container='e2b-qat-shared-kv-graph-v467', source_sha256=pins)
write('spec_v467.json', spec)
job = dict(label='e2b-QAT-shared-KV-graphs-v467', kind='diagnostic', gpus=[0],
    cpu_threads=4, worker_threads=4, max_ram_gib=24, max_gpu_memory_mib={'0':30720}, timeout_seconds=420,
    command=[str(ROOT / 'benchmarks/.venv/bin/python'),
        str(ROOT / 'benchmarks/training_perf/inference_adk_qat_mtp_shared_graph.py'),
        '--spec', str(PREP / 'spec_v467.json'), '--output', '{output}/results'],
    source_sha256={**pins, str(PREP / 'spec_v467.json'):sha(PREP / 'spec_v467.json')},
    decision='Bounded native/split2/native q5 comparison on one loaded model/cache '
        'pool. Both graph variants captured before real warmup; actual graph '
        'identity replay, unchanged exact output gate, original numerical/sampling '
        'contract.4CPU/24GiB/30GiB GPU/420s/20GiB Alex; extra Torch reservation '
        '<=512MiB. No ADK, policy, useful-MFU, sustained or quality claim.')
write('job_v467.json', job)
cpu = dict(label='e2b-QAT-shared-KV-graphs-closure-CPU-v468', kind='cpu', gpus=[],
    cpu_threads=2, worker_threads=2, max_ram_gib=8, timeout_seconds=180,
    command=[str(ROOT / 'benchmarks/.venv/bin/python'),
        str(ROOT / 'benchmarks/training_perf/inference_adk_qat_mtp_shared_graph_cpu.py'),
        '--output', '{output}/results'], source_sha256=job['source_sha256'],
    decision='After successful terminal GPU467: independent source/snapshot checks, '
        'all120replies, exact native/candidate/native arrays/cache counts/stops, '
        'canonical positions, actual candidate graph identities and native restoration. '
        'Reuse original physical-page and full/fused phase verifier.2CPU/8GiB/180s; '
        'no GPU initialization, no task-quality or useful-MFU promotion.')
write('CPU_job_v468.json', cpu)
free = shutil.disk_usage('/alex/gemma_swe_artifacts').free / 2**30
admission = dict(utc=datetime.now(timezone.utc).isoformat(), Alex_free_GiB=free,
    min_Alex_free_GiB=20, storage_eligible=free >= 20, enqueued=False,
    mem_available=next(s for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:')),
    ports_required=[], network='none', source_pins_verified=len(job['source_sha256']))
write('resource_admission_v466.json', admission)
print(json.dumps(admission))
