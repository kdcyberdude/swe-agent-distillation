"""Prepare the unchanged passing12-lane policy for300s warmup plus600s measurement."""
import argparse
import ast
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import shutil
import socket
import subprocess
import sys

from prepare_partition import ROOT, HERE, PERF, sha, save
from prepare_policy_prefix import copy
from gpu_queue import validate
import inference_adk_31b_mtp4_lanes12_warmed as controller


def prepare(admit):
    previous = HERE/'MTP4_lanes12_closed_audit_v4.json'
    result = json.loads(previous.read_text())
    assert result['short_native_lanes12_qualified'] and result['cross_configuration_frozen_passed']
    measured = result['native_diagnostic']
    proof_path = HERE/'MTP4_lanes12_warmed_controller_CPU_v1.json'
    proof = json.loads(proof_path.read_text())
    assert proof['passed'] and proof['tests'] == 5
    for name, digest in proof['source_sha256'].items(): assert sha(Path(name)) == digest
    old_job = json.loads((HERE/'MTP4_lanes12_job_v4.json').read_text())
    for name, digest in old_job['source_sha256'].items(): assert sha(Path(name)) == digest
    spec = json.loads((HERE/'MTP4_lanes12_spec_v4.json').read_text())
    prepared = Path('/alex/gemma_swe_artifacts/31b_mfu50_20261018/MTP4_lanes12_warmed600_v1')
    prepared.mkdir(exist_ok=True)
    for name, digest in spec['prepared_sources_sha256'].items():
        source = Path(spec['prepared'])/name
        assert sha(source) == digest
        copy(source, prepared/name)
    old_bundle = Path(spec['scheduler_module']).parent
    bundle = prepared/'scheduler_bundle'
    bundle.mkdir(exist_ok=True)
    for source in old_bundle.glob('*.py'): copy(source, bundle/source.name)
    for key, value in list(spec.items()):
        if key.endswith('_module') and Path(value).parent == old_bundle:
            spec[key] = str(bundle/Path(value).name)
    driver = PERF/'inference_adk_31b_mtp4_lanes12_warmed.py'
    spec.update(prepared=str(prepared), campaign_driver=str(driver), campaign_driver_sha256=sha(driver))
    spec['overrides']['port'] = 20766
    with socket.socket() as probe: probe.bind(('127.0.0.1', 20766))
    decision = (
        'One full warmed native12lane diagnostic with unchanged short-qualified waiting-first '
        'singleton policy, native1K dispatch/2K compile buffers,14K conservative KV reservation, '
        'original QAT/BF16/standardMTP4/cacheA130/TP1PP6DP1/partition/APCoff/V2/sevenslots. '
        'Short run independently passes all8public/repeat,18frozen and6retained crossconfiguration '
        'comparisons, cache choices, native protocol/placement/geometry/zero preemption and '
        'hardware/power. Its native120s MFU bounds are '
        f"{measured['useful_BF16_reference_MFU_pct_lower']:.6f}-{measured['useful_BF16_reference_MFU_pct_upper']:.6f}% "
        'with '+str(result['maximum_actual_native_running_requests'])+'actual resident requests. '
        'A short startup/growing-history interval cannot establish steady600s/allminutes/near32K. '
        'Five new CPU cases prove12real lanes, first observer clock only at native campaign, '
        'exact300+600s boundary and restoration after failures. Reuse successful native scheduler '
        'CPU source/allocator/dispatch proofs and immutable sources; no repeated GPU microprofile. '
        'Fresh cold engine must pass original8+18+cross6 gates before uninterrupted native '
        '300s warmup and600s measurement. Original129tasks atmostonce/order, natural stops, '
        'samplingtemp.2/top_p.95/no seedoverride/16Kreply/thinking4096/32K/compaction24576/'
        '200tools/800turns/tools/grading remain. Record accepted useful work bounds, all ten '
        'minute MFU/power/DRAM/PCIe windows, actual long replies/context occupancy and whole '
        'cold-model time/energy. Draft/rejected/padding work gets no useful credit. Strict '
        'integer MFU thresholds keep1124.1TFLOP/s unchanged. Preserve first failures and '
        'all original numerical tolerances. Full1501/no-new-loss and native task quality '
        'remain unqualified; no service promotion or goal completion from performance alone. '
        'Expected1150-1350s/1600shardbound,1100spostready collectors,22CPU195GiBhost/'
        'Docker16CPU64GiB/exclusive0-5/GPU6excluded/FIFO/owners preserved. Owned prior whole '
        'warmed run used1.34GiB; retain4GiB planning allowance/16GiB free-space admission '
        'floor without downloads/copies of weights or cleanup. Completion filesystem event '
        'only, queue checks admission/completion/failure.')
    spec['contract'] = decision
    cache = controller.mtp.mtp.base.base.policy.base.contract(spec)
    sys.path.insert(0, str(prepared))
    loader = importlib.util.spec_from_file_location('MTP4_lanes12_warmed_launch_CPU', prepared/'benchmark.py')
    benchmark = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(benchmark)
    controller.configure(benchmark, spec, cache)
    benchmark.IMAGE = spec['image']
    config = benchmark.normalize(json.loads((prepared/'run-config.json').read_text())|spec['overrides'], prepared)
    private = prepared/'CPU_PRIVATE'
    private.mkdir(exist_ok=True)
    command = benchmark.docker_command(config, prepared, private, 'CPU_NO_ENGINE')
    extra = config['vllm_extra_args']
    assert config['measurement_warmup_seconds'] == 300 and config['minutes'] == 10
    assert extra[extra.index('--max-num-seqs')+1] == '12'
    assert extra[extra.index('--max-num-batched-tokens')+1] == '2048'
    assert extra[extra.index('--max-num-scheduled-tokens')+1] == '1024'
    assert extra[extra.index('--scheduler-cls')+1] == controller.mtp.SCHEDULER
    assert extra[extra.index('--worker-extension-cls')+1] == controller.mtp.EXTENSION
    assert config['max_output_tokens'] == 16384 and config['thinking_budget'] == 4096
    assert all(config[k] is None for k in ('temperature', 'top_p', 'seed'))
    assert 'CUDA_VISIBLE_DEVICES='+','.join(spec['serving_gpu_uuids']) in command
    cpu = HERE/'MTP4_lanes12_warmed_launch_CPU_v1.json'
    save(cpu, dict(passed=True, CPU_only=True, GPU_devices=0, model_startups=0, command=command, controller_proof=str(proof_path)))
    path = HERE/'MTP4_lanes12_warmed_spec_v1.json'
    save(path, spec)
    sources = set(map(Path, old_job['source_sha256'])) | {driver, cpu, path, previous, proof_path, Path(__file__).resolve(),
        PERF/'test_inference_adk_31b_mtp4_lanes12_warmed.py', HERE/'audit_MTP4_lanes12_warmed.py',
        HERE/'MTP4_lanes12_warmed_native_audit.py'}
    pending, seen = [driver], set()
    while pending:
        source = pending.pop()
        if source in seen: continue
        seen.add(source)
        for node in ast.walk(ast.parse(source.read_text())):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module] if isinstance(node, ast.ImportFrom) and node.module else []
            for name in names:
                dependency = PERF/(name.split('.')[0]+'.py')
                if dependency.exists():
                    sources.add(dependency)
                    if dependency not in seen: pending.append(dependency)
    job = dict(old_job, label='adk-31b-MTP4-lanes12-warmed600-20261019-v1', timeout_seconds=1600,
        command=[str(ROOT/'benchmarks/.venv/bin/python'), str(PERF/'inference_adk_admitted_campaign.py'),
            '--spec', str(path), '--output', '{output}'], source_sha256={str(p): sha(p) for p in sorted(sources)}, decision=decision)
    validate(job)
    manifest = HERE/'MTP4_lanes12_warmed_job_v1.json'
    save(manifest, job)
    save(HERE/'MTP4_lanes12_warmed_admission_decision_v1.json', dict(CPU_passed=True, native_warmup_seconds=300,
        native_measured_seconds=600, hard_bound_seconds=1600, job_sha256=sha(manifest), decision=decision))
    if admit:
        state = json.loads(subprocess.check_output([sys.executable, str(PERF/'gpu_queue.py'), 'status'], text=True))
        age = (datetime.now(timezone.utc)-datetime.fromisoformat(state['utc'])).total_seconds()
        assert -2 <= age <= 30 and not state['paused'] and not state['sensing_error'] and not state['orphaned_jobs']
        assert 'gpu_queue.py' in Path('/proc', str(state['daemon_pid']), 'cmdline').read_bytes().decode()
        assert job['label'] not in state['running']+state['pending'] and shutil.disk_usage(prepared).free > 16*2**30
        assert 'rw' in subprocess.check_output(['findmnt', '-no', 'OPTIONS', '/alex'], text=True).strip().split(',')
        available = int(next(l.split()[1] for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')))*1024
        assert available > 30*2**30
        for label in state['running']:
            launch = json.loads((ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/label/'launch.json').read_text())
            assert Path('/proc', str(launch['pid'])).exists()
        save(HERE/'MTP4_lanes12_warmed_queue_admission_v1.json', dict(utc=datetime.now(timezone.utc).isoformat(), state=state,
            mem_available_bytes=available, Alex_free_bytes=shutil.disk_usage(prepared).free, existing_owners_preserved=True))
        subprocess.run([sys.executable, str(PERF/'gpu_queue.py'), 'enqueue', str(manifest)], check=True)
    print(json.dumps(dict(prepared=True, admitted=admit, label=job['label'])))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--admit', action='store_true')
    prepare(parser.parse_args().admit)
