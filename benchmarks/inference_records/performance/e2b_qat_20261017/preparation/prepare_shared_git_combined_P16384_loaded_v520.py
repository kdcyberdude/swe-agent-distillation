"""Prepare one guarded combined-cache screen after the real frozen CPU gate passes."""
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[4]
PREP = BASE / 'shared_git_combined_P16384_loaded_v520'
PRELOAD = BASE / 'shared_git_combined_P16384_v518'

def read(path):
    return json.loads(path.read_text())

def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def write(path, data):
    with path.open('x') as stream:
        stream.write(json.dumps(data, indent=2) + '\n')

if __name__ == '__main__':
    gate_path = PRELOAD / 'gate.json'
    gate = read(gate_path)
    assert gate['passed'] and gate['uid'] == gate['gid'] == 0
    assert gate['preload_seconds'] < 180 and gate['async_private_forks'] == 2
    assert gate['parent_single_threaded'] and not gate['torch_imported']
    cohort_path = BASE / 'shared_git_combined_cohort_v512/cohort.json'
    cohort = read(cohort_path)
    assert cohort['canonical_inputs'] == cohort['reused_native_controls'] == 129
    assert cohort['cache_verified_after_all_mutations'] and cohort['seed_verified_after_all_mutations']
    plan = read(PRELOAD / 'CPU_plan_v519.json')
    prepared = Path(plan['prepared'])
    assert all(sha(prepared / name) == digest for name, digest in plan['prepared_sources_sha256'].items())
    parent = BASE / 'prefill16384_v502_cache'
    control_audit_path = parent / 'closed_audit_P16384_v502_cache.json'
    control_audit = read(control_audit_path)
    assert control_audit['valid_short_screen'] and control_audit['source_pins_verified'] >= 819
    assert control_audit['metrics']['label'] == read(parent / 'job.json')['label']
    assert control_audit['metrics']['observed_step_MFU_pct_lower'] > 40
    assert not control_audit['metrics']['context_failures'] and not control_audit['metrics']['task_errors']
    spec = read(parent / 'run_spec.json')
    parent_config = read(parent / 'prepared_sources/run-config.json')
    config = read(prepared / 'run-config.json')
    changed = {k for k in set(config) | set(parent_config) if config.get(k) != parent_config.get(k)}
    assert changed == {'port', 'compaction_state_dir', 'combined_snapshot_cache'}, changed
    assert config['port'] == 21920
    initial_state = Path(config['compaction_state_dir']) / 'state.json'
    assert sha(initial_state) == '6a31192a3e606dafe7b3808143f81dda788091b1f159ec414392771f997b61ed'
    controller = PRELOAD / 'cache_fork_runner_180.py'
    policy = ('Original native P16384 control QAT/BF16/nativeMTP4 standard verifier/M32/local2D/guardedq5, '
        'TP1/PP1/DP6/API6/B128/P16384/.95KV/32768ceiling, setup16/26CPU/200GiB Docker, '
        'original task/tool/prompt/sampling/stopping/caps and exact14K initial adaptive state. '
        'Only qualified pack-free PAX private snapshot cache plus immutable Git alternates/private '
        'index refresh, read-only cache mount/header, declared180second startup-ready wait and '
        'fresh port/state/output namespace differ. Original source/compiler/model, startup64GiB/'
        'runtime16GiB disk, native task/campaign clocks, numerical and zero-loss quality gates remain. '
        'One480warmup/120measured-second dynamic-trajectory screen records useful MFU, uncached '
        'prefill, sampled/completed generation, board power/energy, DRAM/PCIe and context/task '
        'errors. CPU511/512/513/519 gates establish metadata/Git/isolation/preload behavior only; '
        'they cannot resolve loaded supply/model interaction. No causal speedup, full32K useful '
        'occupancy, task accuracy or600second/all-ten-minute50% claim. Cost1800seconds, '
        'exclusive physicalGPUs0-5,26CPU/208GiB queue RAM, GPU6excluded.')
    spec.update(prepared=str(prepared), prepared_sources_sha256=plan['prepared_sources_sha256'],
        records=str(BASE.parent / 'runs_shared_git_combined_P16384_loaded_v520'), user_policy=policy,
        combined_cohort_gate=str(cohort_path), combined_cohort_gate_sha256=sha(cohort_path),
        combined_preload_gate=str(gate_path), combined_preload_gate_sha256=sha(gate_path),
        snapshot_cache_manifest_sha256=sha(Path(config['combined_snapshot_cache']) / 'manifest.json'),
        cache_fork_runner=str(controller), cache_fork_runner_sha256=sha(controller))
    spec['native_P16384_control_audit'] = str(control_audit_path)
    spec['native_P16384_control_audit_sha256'] = sha(control_audit_path)
    write(PREP / 'run_spec.json', spec)
    job = read(parent / 'job.json')
    assert all(sha(path) == digest for path, digest in job['source_sha256'].items())
    sources = dict(job['source_sha256'])
    for name in spec['prepared_sources_sha256']:
        mirror = PRELOAD / 'prepared_sources' / name
        assert sha(mirror) == sha(prepared / name)
        sources[str(mirror)] = sha(mirror)
    for path in [Path(__file__), ROOT / 'benchmarks/training_perf/inference_adk_qat_combined_git_adk.py',
        ROOT / 'benchmarks/training_perf/inference_adk_combined_preload.py',
        ROOT / 'benchmarks/training_perf/inference_adk_shared_git_cohort.py',
        PRELOAD / 'source_derivation.json', PRELOAD / 'CPU_plan_v519.json', PRELOAD / 'controller_derivation_180.json',
        PRELOAD / 'config_derivation.json', control_audit_path,
        controller, gate_path, PRELOAD / 'witness.json', PRELOAD / 'preload_time.json',
        PRELOAD / 'CPU_receipt.json', PRELOAD / 'README.md', cohort_path,
        BASE / 'shared_git_combined_cohort_v512/closed_audit.json',
        BASE / 'shared_git_combined_cohort_v512/native-controls.json',
        PREP / 'README.md', PREP / 'run_spec.json']:
        sources[str(path)] = sha(path)
    status = json.loads(subprocess.check_output([sys.executable, '-B', str(ROOT / 'benchmarks/training_perf/gpu_queue.py'), 'status'], text=True))
    write(PREP / 'queue_before.json', status)
    listeners = subprocess.check_output(['ss', '-ltnH'], text=True)
    occupied = {int(line.split()[3].rsplit(':',1)[1]) for line in listeners.splitlines()}
    assert not occupied & set(range(21920, 21926))
    free = shutil.disk_usage(prepared).free / 2**30
    assert free >= 64
    admission = dict(utc=datetime.now(timezone.utc).isoformat(), Alex_free_GiB=free,
        MemAvailable=next(s for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:')),
        source_pins_verified=len(sources), native_CPU_gates=[511,512,513,519],
        CPU513_preload_seconds=gate['preload_seconds'], GPUs=list(range(6)), GPU6_excluded=True,
        port_range=[21920,21925], running=status['running'], pending=status['pending'],
        guards_GiB=dict(startup=64,runtime=16), initial_state_sha256=sha(initial_state),
        changed_config_fields=sorted(changed), scope='Preparation/admission checks only. Queue owns physical GPU allocation; existing owners remain unavailable.')
    write(PREP / 'admission.json', admission)
    sources[str(PREP / 'admission.json')] = sha(PREP / 'admission.json')
    job.update(label='adk-e2b-qat-combined-cache-P16384-20261019-v520',
        command=[str(ROOT / 'benchmarks/.venv/bin/python'),
            str(ROOT / 'benchmarks/training_perf/inference_adk_qat_combined_git_adk.py'),
            '--spec', str(PREP / 'run_spec.json'), '--output', '{output}'],
        source_sha256=sources, decision=policy)
    assert job['gpus'] == list(range(6)) and job['cpu_threads'] == 26 and job['max_ram_gib'] == 208
    assert job['timeout_seconds'] == 1800
    write(PREP / 'job.json', job)
    print(json.dumps(admission, indent=2))
