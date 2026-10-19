"""Freeze one existing MTP4 engine with300s native warmup plus600s measurement."""
import argparse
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
import inference_adk_31b_mtp4_warmed as controller


def prepare(admit):
    previous = HERE/'MTP4_native_closed_audit_v2.json'
    result = json.loads(previous.read_text())
    assert result['short_native_MTP4_diagnostic_qualified'] and result['public_repeat_completed_passed']
    baseline = HERE/'native_warmed_closed_audit_v1.json'
    assert json.loads(baseline.read_text())['valid_600second_window']
    tests = Path('/tmp/31b-MTP4-warmed-CPU-v2.log').read_text()
    assert '4 passed' in tests
    old_job = json.loads((HERE/'MTP4_native_job_v2.json').read_text())
    for source, digest in old_job['source_sha256'].items(): assert sha(Path(source)) == digest
    spec = json.loads((HERE/'MTP4_native_spec_v2.json').read_text())
    prepared = Path('/alex/gemma_swe_artifacts/31b_mfu50_20261018/MTP4_warmed600_v1')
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
    driver = PERF/'inference_adk_31b_mtp4_warmed.py'
    spec.update(prepared=str(prepared), campaign_driver=str(driver), campaign_driver_sha256=sha(driver))
    spec['overrides']['port'] = 20756
    with socket.socket() as probe: probe.bind(('127.0.0.1', 20756))
    decision = (
        'One unchanged native four-draft model engine; original8 public/repeat canary must pass before '
        'any native agent starts. Closed120s canary/native diagnostic is valid21.563-30.219% useful '
        'MFU/111.475 outputtokens/s/67.934% draft acceptance, versus native warmed600s13.810-16.514% '
        'and51.173 outputtokens/s. Dynamic histories differ, so no matched speedup is qualified. '
        'Cheaper short data cannot determine sustained long-history behavior. Run300s uninterrupted '
        'six-agent native warmup then exactly600s/all10minute work/counter/power windows, at most900s '
        'native actor lifetime. Observer clock starts only at native warmup; canary timing remains '
        'separate. Existing four-draft native constructor/worker/startup/canary and original warmed '
        'task/deadline tests are reused unchanged. Four targeted CPU regressions cover private '
        'bindings/cleanup, native normalization and exclusion of canary time from observer windows. '
        'Same129 task identity/order atmostonce, native tools/graders/temp.2/top_p.95/no seedoverride/'
        '16Koutput/thinking4096/32K/compaction24576/200tools/800turns, targetQAT/BF16KV+activations/'
        'nativeMarlin/FP32reduce, official QAT assistant snapshot/localPP1/targetPP6/standardverifier/'
        'nativebody/own1024head/embeddingalias/KVdonors58,58,58,59, TP1PP6DP1/layers12,12,8,9,7,12/'
        '.8VRAM/maxseq6/2048capacity/effective1K/APCoff/V2/sevenslots/castpreserve1/otherflags0. '
        'No CPUfeedback/coalescing/precision change. Allaccepted usefulAPI work only; no draft/'
        'rejected/padding credit. Original first failures and all trajectories/patches/grades retained. '
        'All10 native MFU/power/DRAM/PCIe intervals and wholecold energy audited independently. '
        'Existing1501 castpolicy quality does not qualifyMTP4; full1501/native task-quality/useful '
        'near32K/noqualityloss and matched wholejob obligations remain. Do not promote defaults. '
        'Expected1100-1300s/1600shardqueuebound/1100scounters,22CPU195GiBhost/Docker16CPU64GiB, '
        'exclusivephysical0-5/GPU6excluded/FIFO/liveownerspreserved; completion-triggered observation '
        'only, no automatic successor or service/system/hardware changes.')
    spec['contract'] = decision
    cache = controller.mtp.base.base.policy.base.contract(spec)
    sys.path.insert(0, str(prepared))
    loader = importlib.util.spec_from_file_location('MTP4_warmed_launch_CPU', prepared/'benchmark.py')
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
    assert json.loads(extra[extra.index('--speculative-config')+1])['num_speculative_tokens'] == 4
    assert extra[extra.index('--worker-extension-cls')+1] == controller.mtp.EXTENSION
    assert extra[extra.index('--scheduler-cls')+1] == controller.mtp.SCHEDULER
    assert config['max_output_tokens'] == 16384 and config['thinking_budget'] == 4096
    assert all(config[k] is None for k in ('temperature', 'top_p', 'seed'))
    assert 'CUDA_VISIBLE_DEVICES='+','.join(spec['serving_gpu_uuids']) in command
    assert json.loads((private/'request_pipeline_mode.json').read_text()) == dict(phase='MTP4_public_canary', isolated=False)
    for key, value in controller.mtp.base.base.policy.POLICY.items(): assert command.count(key+'='+value) == 1
    cpu = HERE/'MTP4_warmed_CPU_v2.json'
    save(cpu, dict(passed=True, cases=4, output=tests, command=command, GPU_devices=0, model_startups=0,
        original_MTP4_and_native_sampling_preserved=True, observer_excludes_canary=True))
    path = HERE/'MTP4_warmed_spec_v2.json'
    save(path, spec)
    sources = set(map(Path, old_job['source_sha256'])) | {driver, cpu, path, previous, baseline,
        Path(__file__).resolve(), PERF/'inference_adk_31b_native_warmed.py',
        PERF/'inference_adk_quality_counter_budget.py', PERF/'test_inference_adk_31b_mtp4_warmed.py',
        HERE/'MTP4_warmed_work_audit.py', HERE/'audit_MTP4_warmed.py'}
    job = dict(old_job, label='adk-31b-MTP4-warmed600-20261019-v1', timeout_seconds=1600,
        command=[str(ROOT/'benchmarks/.venv/bin/python'), str(PERF/'inference_adk_admitted_campaign.py'),
            '--spec', str(path), '--output', '{output}'],
        source_sha256={str(p):sha(p) for p in sorted(sources)}, decision=decision)
    validate(job)
    manifest = HERE/'MTP4_warmed_job_v2.json'
    save(manifest, job)
    save(HERE/'MTP4_warmed_admission_decision_v2.json', dict(CPU_passed=True, warmup_seconds=300,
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
        save(HERE/'MTP4_warmed_queue_admission_v2.json', dict(utc=datetime.now(timezone.utc).isoformat(), state=state,
            mem_available_bytes=available, Alex_free_bytes=shutil.disk_usage(prepared).free, existing_owners_preserved=True))
        subprocess.run([sys.executable, str(PERF/'gpu_queue.py'), 'enqueue', str(manifest)], check=True)
    print(json.dumps(dict(prepared=True, admitted=admit, label=job['label'])))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--admit', action='store_true')
    prepare(parser.parse_args().admit)
