"""Freeze one MTP4 serial/concurrent-singleton/serial history screen."""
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
import inference_adk_31b_mtp4_isolated_history as controller


def prepare(admit):
    previous = HERE/'MTP4_native_closed_audit_v2.json'
    result = json.loads(previous.read_text())
    assert result['short_native_MTP4_diagnostic_qualified'] and result['public_repeat_completed_passed']
    baseline = HERE/'native_warmed_closed_audit_v1.json'
    assert json.loads(baseline.read_text())['valid_600second_window']
    tests = Path('/tmp/31b-MTP4-isolated-controller-CPU-v1.log').read_text()
    assert '4 passed' in tests
    audit_tests = Path('/tmp/31b-MTP4-isolated-audit-CPU-v1.log').read_text()
    assert '4 passed' in audit_tests
    old_job = json.loads((HERE/'MTP4_native_job_v2.json').read_text())
    for source, digest in old_job['source_sha256'].items(): assert sha(Path(source)) == digest
    spec = json.loads((HERE/'MTP4_native_spec_v2.json').read_text())
    prepared = Path('/alex/gemma_swe_artifacts/31b_mfu50_20261018/MTP4_isolated_history_v1')
    prepared.mkdir(exist_ok=True)
    for name, digest in spec['prepared_sources_sha256'].items():
        source = Path(spec['prepared'])/name
        assert sha(source) == digest
        copy(source, prepared/name)
    old_bundle = Path(spec['scheduler_module']).parent
    bundle = prepared/'scheduler_bundle'
    bundle.mkdir(exist_ok=True)
    for source in old_bundle.glob('*.py'): copy(source, bundle/source.name)
    for name in ('inference_31b_mtp4_isolated.py', 'inference_31b_request_pipeline.py'):
        copy(PERF/name, bundle/name)
    for key, value in list(spec.items()):
        if key.endswith('_module') and Path(value).parent == old_bundle:
            spec[key] = str(bundle/Path(value).name)
    proof_path = HERE/'MTP4_isolated_installed_CPU_v2.json'
    proof = json.loads(proof_path.read_text())
    assert proof['returncode'] == 0
    for source, digest in proof['source_sha256'].items(): assert sha(Path(source)) == digest
    native = json.loads(proof['stdout'].splitlines()[-1])
    assert native['native_generated_admission_source_guard_passed'] and native['native_virtual_MTP_placeholder_and_eligibility_methods_preserved']
    driver = PERF/'inference_adk_31b_mtp4_isolated_history.py'
    spec.update(prepared=str(prepared), campaign_driver=str(driver), campaign_driver_sha256=sha(driver))
    spec['overrides']['port'] = 20757
    with socket.socket() as probe: probe.bind(('127.0.0.1', 20757))
    decision = (
        'Prepare one new MTP4 singleton scheduling composition, preserving the native MTP4 helper/standard '
        'verifier/target QAT/assistant QAT/BF16/FP32 reductions and all original sources/failed gates. '
        'Existing120s native MTP4 passes8original public-repeat checks and measures21.56-30.22% useful '
        'MFU/111.475outputtokens/s, with some combined request batches. Upstream PP scheduling RFC50853 '
        'identifies greedy request packing as a pipeline bubble mechanism; local dispatch counts are '
        'not GPU bubble times. Reuse exact source-guarded native singleton admission predicates and '
        'fair rotation under the original HistoryBudgetScheduler TP1PP6DP1/maxseq6/engine2048/actual1K/'
        '32K/APCoff/V2/sevenslots. Original AsyncScheduler virtual MTP placeholders, six-step decode '
        'eligibility, native feedback/draft state and KV reservation remain intact. Installed CPU import '
        'proves callback identities and three wrapper restoration cases; first missing-return CPU failure '
        'is retained/fixed before anyGPU. Four controller CPU regressions and actual launch normalization '
        'pass. No new arithmetic/kernel, precision, head, KV or admission-cap bypass. In one engine '
        'require original8math/public/repeat gates first; then the six original retained SWE first-turn '
        'histories in serial-before/concurrent-singleton6/serial-after, original natural2048 cap/greedy42/'
        'top5/5e-4/token/text/finish/cache0/preempt0. Stop on first failed original gate, no tolerance '
        'relaxation/retry/reselection/forced generation. Independent auditor gradescanary and verifies '
        'all18 replies, exactprefillchunkgeometry, real6 overlappingrequests, nativeMTP witnesses, '
        'counter/power/DRAM/PCIe/device/source/collector/wholecold energy. Compare only to matched '
        'serial brackets; it does not qualify gain against existing native concurrent MTP4. All first '
        'responses/failures/trajectories remain. This is a cheaper screen before another native600s '
        'run, not native agents/full1501/taskquality/useful near32K/noqualityloss/50% qualification. '
        'Expected350-600s/1000squeuehardbound/660scounters,22CPU195GiBhost/Docker16CPU64GiB, '
        'exclusivephysical0-5/GPU6excluded/FIFO/liveownerspreserved; no default/system/hardware change '
        'or automatic successor. User prefers completion-triggered checks, no routine GPU polling.')
    spec['contract'] = decision
    cache = controller.mtp.base.base.policy.base.contract(spec)
    sys.path.insert(0, str(prepared))
    loader = importlib.util.spec_from_file_location('MTP4_isolated_history_launch_CPU', prepared/'benchmark.py')
    benchmark = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(benchmark)
    controller.configure(benchmark, spec, cache)
    benchmark.IMAGE = spec['image']
    config = benchmark.normalize(json.loads((prepared/'run-config.json').read_text())|spec['overrides'], prepared)
    private = prepared/'CPU_PRIVATE'
    private.mkdir(exist_ok=True)
    command = benchmark.docker_command(config, prepared, private, 'CPU_NO_ENGINE')
    extra = config['vllm_extra_args']
    assert config.get('measurement_warmup_seconds', 0) == 0 and config['minutes'] == 10
    assert json.loads(extra[extra.index('--speculative-config')+1])['num_speculative_tokens'] == 4
    assert extra[extra.index('--worker-extension-cls')+1] == controller.mtp.EXTENSION
    assert extra[extra.index('--scheduler-cls')+1] == controller.SCHEDULER
    assert config['max_output_tokens'] == 16384 and config['thinking_budget'] == 4096
    assert all(config[k] is None for k in ('temperature', 'top_p', 'seed'))
    assert 'CUDA_VISIBLE_DEVICES='+','.join(spec['serving_gpu_uuids']) in command
    assert json.loads((private/'request_pipeline_mode.json').read_text()) == dict(phase='MTP4_public_canary', isolated=False)
    for key, value in controller.mtp.base.base.policy.POLICY.items(): assert command.count(key+'='+value) == 1
    cpu = HERE/'MTP4_isolated_history_CPU_v2.json'
    save(cpu, dict(passed=True, cases=4, output=tests, command=command, GPU_devices=0, model_startups=0,
        original_MTP4_and_frozen_histories_preserved=True, installed_CPU_proof=str(proof_path), auditor_CPU_output=audit_tests))
    path = HERE/'MTP4_isolated_history_spec_v2.json'
    save(path, spec)
    sources = set(map(Path, old_job['source_sha256'])) | {driver, cpu, path, previous, baseline,
        Path(__file__).resolve(), PERF/'inference_adk_31b_native_warmed.py',
        PERF/'inference_adk_quality_counter_budget.py', PERF/'test_inference_adk_31b_mtp4_isolated_history.py',
        HERE/'MTP4_isolated_history_work_audit.py', HERE/'audit_MTP4_isolated_history.py', proof_path,
        PERF/'inference_31b_mtp4_isolated.py', HERE/'probe_MTP4_isolated_scheduler_CPU.py',
        HERE/'audit_cast_mixed_history.py', HERE/'audit_natural_pipeline.py', HERE/'audit_long_context_v2.py',
        HERE/'test_MTP4_isolated_history_audit.py'}
    job = dict(old_job, label='adk-31b-MTP4-isolated-history-20261019-v1', timeout_seconds=1000,
        command=[str(ROOT/'benchmarks/.venv/bin/python'), str(PERF/'inference_adk_admitted_campaign.py'),
            '--spec', str(path), '--output', '{output}'],
        source_sha256={str(p):sha(p) for p in sorted(sources)}, decision=decision)
    validate(job)
    manifest = HERE/'MTP4_isolated_history_job_v2.json'
    save(manifest, job)
    save(HERE/'MTP4_isolated_history_admission_decision_v2.json', dict(CPU_passed=True, original_public_canary_responses=8,
        frozen_history_responses=18, hard_bound_seconds=1000, job_sha256=sha(manifest), decision=decision))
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
        save(HERE/'MTP4_isolated_history_queue_admission_v2.json', dict(utc=datetime.now(timezone.utc).isoformat(), state=state,
            mem_available_bytes=available, Alex_free_bytes=shutil.disk_usage(prepared).free, existing_owners_preserved=True))
        subprocess.run([sys.executable, str(PERF/'gpu_queue.py'), 'enqueue', str(manifest)], check=True)
    print(json.dumps(dict(prepared=True, admitted=admit, label=job['label'])))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--admit', action='store_true')
    prepare(parser.parse_args().admit)
