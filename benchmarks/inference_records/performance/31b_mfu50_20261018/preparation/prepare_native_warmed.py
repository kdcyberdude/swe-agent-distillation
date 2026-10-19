"""Freeze one warmed600s native SWE measurement; no inference-policy changes."""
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
import inference_adk_31b_native_warmed as controller


def prepare(admit):
    quality = HERE/'cast_quality_coverage_complete_v1.json'
    previous = HERE/'native_parallel_closed_audit_v1.json'
    assert json.loads(quality.read_text())['full_quality_qualified']
    assert json.loads(previous.read_text())['short_native_diagnostic_complete']
    tests = Path('/tmp/31b-native-warmed-CPU-v1.log').read_text()
    assert '2 passed' in tests
    spec = json.loads((HERE/'native_parallel_spec_v1.json').read_text())
    prepared = Path('/alex/gemma_swe_artifacts/31b_mfu50_20261018/native_warmed600_v1')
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
    driver = PERF/'inference_adk_31b_native_warmed.py'
    spec.update(prepared=str(prepared), campaign_driver=str(driver), campaign_driver_sha256=sha(driver))
    spec['overrides']['port'] = 20752
    with socket.socket() as probe: probe.bind(('127.0.0.1', 20752))
    decision = (
        'User final target is native31B QAT/BF16 SWE agents with long replies/useful near32K, '
        '>50% useful BF16/FP32-reference MFU for600s/all10minutes, noqualityloss, prefill/generation/'
        'power/energy/DRAM/PCIe and wholejob time/energy. Existing finite castpolicy passes all1501 '
        'firstresponses/all1458originalcorrect. Existing120snative6lane diagnostic is closed/clean '
        'but measured only11.36-18.98%MFUbounds and1731-11245prompttokens with no completedtasks; '
        'it does not characterize warmed near32K agents. A600s postwarmup native window is needed '
        'before extrapolating short startup measurements or claiming a decode hardware limit. '
        'One300s uninterrupted native warmup then600s fixed wall measurement, total900spostready, '
        'same129originalselectedtasks in originalorder admitted atmostonce across6lanes. Preserve '
        'task setup/tools/grading/waits/actor sampling/defaulttemp.2/top_p.95/no override seed/'
        'maxoutput16384/thinking4096/32K/compaction24576/max200toolcalls/max800turns. No forced '
        'generation, prompt padding, task repetition, referencecontinuation or completedrun retry. '
        'Unchanged proven request-isolated native1K scheduler/fairrotation, TP1PP6DP1/partition '
        '12/12/8/9/7/12/maxseq6/.8VRAM/2048capacity/APCoff/V2/sevenslots/castpreservation1/otherflags0. '
        'Original GPU feedback stays; CPUtransport/MTP/coalescing are not enabled. All original '
        'native runtime/model/device kernels, weights, BF16 activation/KV and numerical policy stay. '
        'Only measurement lifetime changes. Actual measurement_warmup_seconds300 passes through '
        'native observer; legacy summary measured_minutes includes900s, explicit postwarmup600s '
        'and monotonic boundaries bind the audit. Existing bounded quality collector wrapper '
        'extends this private process to1100s, enough for900s plus cleanup/export. Actual context '
        'and natural reply lengths must be observed; compaction/configured32K do not prove useful '
        'near32K. Retain wholly-contained-call lower/crossing and unfinished-call upper FLOP '
        'bounds, all10minute windows, fixed sixboard power/energy/DRAM/PCIe, latency observations, '
        'task outcomes and wholecold time/energy. No prorating/cancelled-work/padding credit. '
        'No qualification from early task exhaustion, errors, shortwindow or missingcountercoverage. '
        'Two targeted CPU regressions preserve task identity/six overlapping lanes and exact900s '
        'deadline/300+600boundaries/no late task dispatch. Original native controller/observer/'
        'bounds tests remain unchanged. This is one diagnostic; full native quality/50% milestones '
        'require independent audits, not an automatic goalcompletion. Expected1100-1300s including '
        'coldstartup/cleanup,1600squeuehardbound/1100scounters,22CPU195GiBhost/Docker16CPU64GiB, '
        'exclusivephysical0-5/GPU6excluded/FIFO/liveownerspreserved. No service/system/hardware change.')
    spec['contract'] = decision
    cache = controller.native.pipeline.policy.base.contract(spec)
    sys.path.insert(0, str(prepared))
    loader = importlib.util.spec_from_file_location('native_warmed_launch_CPU', prepared/'benchmark.py')
    benchmark = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(benchmark)
    controller.configure(benchmark, spec, cache)
    benchmark.IMAGE = spec['image']
    config = benchmark.normalize(json.loads((prepared/'run-config.json').read_text())|spec['overrides'], prepared)
    private = prepared/'CPU_PRIVATE'
    private.mkdir(exist_ok=True)
    command = benchmark.docker_command(config, prepared, private, 'CPU_NO_ENGINE')
    assert config['measurement_warmup_seconds'] == 300 and config['minutes'] == 10
    assert config['max_output_tokens'] == 16384 and config['thinking_budget'] == 4096
    assert all(config[k] is None for k in ('temperature', 'top_p', 'seed'))
    assert config['vllm_extra_args'] == spec['overrides']['vllm_extra_args'] + [
        '--scheduler-cls', 'inference_31b_isolated_budget.IsolatedBudgetScheduler',
        '--worker-extension-cls', controller.native.pipeline.policy.EXTENSION]
    assert 'CUDA_VISIBLE_DEVICES='+','.join(spec['serving_gpu_uuids']) in command
    for key, value in controller.native.pipeline.policy.POLICY.items(): assert command.count(key+'='+value) == 1
    cpu = HERE/'native_warmed_CPU_v1.json'
    save(cpu, dict(passed=True, cases=2, output=tests, command=command, GPU_devices=0, model_startups=0,
        original_sampling_and_warmup_launch_verified=True))
    path = HERE/'native_warmed_spec_v1.json'
    save(path, spec)
    sources, pending = set(), [driver, PERF/'inference_adk_admitted_campaign.py']
    while pending:
        source = pending.pop()
        if source in sources: continue
        sources.add(source)
        for node in ast.walk(ast.parse(source.read_text())):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module] if isinstance(node, ast.ImportFrom) and node.module else []
            for name in names:
                dependency = PERF/(name.split('.')[0]+'.py')
                if dependency.exists(): pending.append(dependency)
    sources.update([path, cpu, quality, previous, Path(__file__).resolve(), PERF/'gpu_queue.py',
        PERF/'test_inference_adk_31b_native_warmed.py', ROOT/'benchmarks/gpu_setup/run.py'])
    job = dict(label='adk-31b-native-warmed600-20261019-v1', kind='performance', gpus=list(range(6)),
        cpu_threads=22, worker_threads=1, max_ram_gib=195, timeout_seconds=1600,
        command=[str(ROOT/'benchmarks/.venv/bin/python'), str(PERF/'inference_adk_admitted_campaign.py'),
                 '--spec', str(path), '--output', '{output}'],
        source_sha256={str(p):sha(p) for p in sorted(sources)}, decision=decision)
    validate(job)
    manifest = HERE/'native_warmed_job_v1.json'
    save(manifest, job)
    save(HERE/'native_warmed_admission_decision_v1.json', dict(CPU_passed=True, warmup_seconds=300,
        measurement_seconds=600, hard_bound_seconds=1600, job_sha256=sha(manifest), decision=decision))
    if admit:
        state = json.loads(subprocess.check_output([sys.executable, str(PERF/'gpu_queue.py'), 'status'], text=True))
        age = (datetime.now(timezone.utc)-datetime.fromisoformat(state['utc'])).total_seconds()
        assert -2 <= age <= 30 and not state['paused'] and not state['sensing_error'] and not state['orphaned_jobs']
        assert 'gpu_queue.py' in Path('/proc', str(state['daemon_pid']), 'cmdline').read_bytes().decode()
        assert job['label'] not in state['running']+state['pending'] and shutil.disk_usage(prepared).free > 50*2**30
        assert 'rw' in subprocess.check_output(['findmnt', '-no', 'OPTIONS', '/alex'], text=True).strip().split(',')
        available = int(next(l.split()[1] for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')))*1024
        assert available > 30*2**30
        for label in state['running']:
            launch = json.loads((ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/label/'launch.json').read_text())
            assert Path('/proc', str(launch['pid'])).exists()
        save(HERE/'native_warmed_queue_admission_v1.json', dict(utc=datetime.now(timezone.utc).isoformat(), state=state,
            mem_available_bytes=available, Alex_free_bytes=shutil.disk_usage(prepared).free, existing_owners_preserved=True))
        subprocess.run([sys.executable, str(PERF/'gpu_queue.py'), 'enqueue', str(manifest)], check=True)
    print(json.dumps(dict(prepared=True, admitted=admit, label=job['label'])))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--admit', action='store_true')
    prepare(parser.parse_args().admit)
