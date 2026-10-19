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
import inference_adk_31b_mtp4_cached_isolated_history as controller


def prepare(admit):
    cache_proof = HERE/'MTP4_cache_control_closed_audit_v1.json'
    assert json.loads(cache_proof.read_text())['controlled_cache_effect_qualified']
    previous = HERE/'MTP4_native_closed_audit_v2.json'
    result = json.loads(previous.read_text())
    assert result['short_native_MTP4_diagnostic_qualified'] and result['public_repeat_completed_passed']
    baseline = HERE/'native_warmed_closed_audit_v1.json'
    assert json.loads(baseline.read_text())['valid_600second_window']
    tests = Path('/tmp/31b-MTP4-cached-isolated-CPU-v1.log').read_text()
    assert '2 passed' in tests
    audit_tests = Path('/tmp/31b-MTP4-isolated-audit-CPU-v1.log').read_text()
    assert '4 passed' in audit_tests
    old_job = json.loads((HERE/'MTP4_native_job_v2.json').read_text())
    for source, digest in old_job['source_sha256'].items(): assert sha(Path(source)) == digest
    spec = json.loads((HERE/'MTP4_native_spec_v2.json').read_text())
    prepared = Path('/alex/gemma_swe_artifacts/31b_mfu50_20261018/MTP4_cached_isolated_history_v1')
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
    driver = PERF/'inference_adk_31b_mtp4_cached_isolated_history.py'
    spec.update(prepared=str(prepared), campaign_driver=str(driver), campaign_driver_sha256=sha(driver))
    seed_receipt = HERE/'MTP4_cold_canary_autotune_comparison_CPU_v1.json'
    spec.update(cache_control_receipt=str(seed_receipt),cache_control_receipt_sha256=sha(seed_receipt),cache_control_phase='A1')
    spec['overrides']['port'] = 20761
    with socket.socket() as probe: probe.bind(('127.0.0.1', 20761))
    decision = (
        'Resume the original26-response MTP4 singleton scheduling screen with a concrete cache fix, '
        'not a retry of unchanged inputs. Original cold trial stopped at GSM340 before isolation '
        'was enabled. PredeclaredA/B/A study completed: allA1/A2 original8canaries and cross-cold '
        'token/text/finish/top5/5e-4 comparisons match the original passing source; B reproduces '
        'the original3responses/wrong340 with130retained configs in everyphase. Cache-input effect '
        'is independently qualified, not full quality or a first internal kernel identification. '
        'Pin the complete original validatedA130 JSON native cache choices in new private caches, '
        'leaving originals/failures immutable. Same native QAT/BF16/standardMTP4/localPP1/targetPP6/'
        'embeddingalias/ownhead/KVdonors/nativebody/TP1PP6DP1/layers12,12,8,9,7,12/.8/maxseq6/'
        'engine2048/actual1K/APCoff/V2/sevenslots/castpreserve1/otherflags0 and native GPU feedback. '
        'Original8public/repeat gate before any history; then the exact six retained real SWE '
        'first-turn histories, serial/concurrent-singleton6/serial, natural2048/greedy42/top5/'
        '5e-4/token/text/finish/cache0/preempt0, exactprefillchunks/native placeholders/eligibility. '
        'First loss/repeat/frozen failure stops with no retries, changes to prompts/caps, or '
        'tolerance relaxation. Final130 cached choices independently retained/checked. Two new '
        'private-wrapper CPU cases and actual frozen launch pass; unchanged earlier four controller/'
        'four auditor/native-source/three wrapper and260nativecache-loader evidence reused. '
        'Measure actualrequests, accepted useful work, boardpower/energy/DRAM/PCIe/device/runtime/'
        'source/collector and wholecold energy. Gains only compare matched serial brackets; no '
        'qualified native concurrent improvement or original1501/no-loss/taskquality/native600s/'
        '50% goal from this screen. Existing MTP4 native600 remains33.89-36.84% with long4124reply/'
        '32066context but fullqualitypending. Expected350-600s/1000shardbound/660scounters/'
        '22CPU195GiBhost/Docker16CPU64GiB/all0-5exclusive/GPU6excluded/FIFO/liveownerspreserved. '
        'Completion-triggered check only, no automatic successor/default/system/hardware change.')
    spec['contract'] = decision
    cache = controller.base.mtp.base.base.policy.base.contract(spec)
    sys.path.insert(0, str(prepared))
    loader = importlib.util.spec_from_file_location('MTP4_cached_isolated_history_launch_CPU', prepared/'benchmark.py')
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
    assert extra[extra.index('--worker-extension-cls')+1] == controller.base.mtp.EXTENSION
    assert extra[extra.index('--scheduler-cls')+1] == controller.base.SCHEDULER
    assert config['max_output_tokens'] == 16384 and config['thinking_budget'] == 4096
    assert all(config[k] is None for k in ('temperature', 'top_p', 'seed'))
    assert 'CUDA_VISIBLE_DEVICES='+','.join(spec['serving_gpu_uuids']) in command
    assert len(json.loads((private/'cache_control_seed.json').read_text())) == 130
    assert json.loads((private/'request_pipeline_mode.json').read_text()) == dict(phase='MTP4_public_canary', isolated=False)
    for key, value in controller.base.mtp.base.base.policy.POLICY.items(): assert command.count(key+'='+value) == 1
    cpu = HERE/'MTP4_cached_isolated_history_CPU_v2.json'
    save(cpu, dict(passed=True, cases=2, output=tests, command=command, GPU_devices=0, model_startups=0,
        original_MTP4_and_frozen_histories_preserved=True, installed_CPU_proof=str(proof_path), auditor_CPU_output=audit_tests))
    path = HERE/'MTP4_cached_isolated_history_spec_v2.json'
    save(path, spec)
    sources = set(map(Path, old_job['source_sha256'])) | {driver, cpu, path, previous, baseline,
        Path(__file__).resolve(), PERF/'inference_adk_31b_native_warmed.py',
        PERF/'inference_adk_quality_counter_budget.py', PERF/'test_inference_adk_31b_mtp4_cached_isolated_history.py',
        HERE/'MTP4_cached_isolated_history_work_audit.py', HERE/'audit_MTP4_cached_isolated_history.py', proof_path,
        PERF/'inference_31b_mtp4_isolated.py', HERE/'probe_MTP4_isolated_scheduler_CPU.py',
        HERE/'audit_cast_mixed_history.py', HERE/'audit_natural_pipeline.py', HERE/'audit_long_context_v2.py',
        HERE/'test_MTP4_isolated_history_audit.py', cache_proof, seed_receipt,
        PERF/'inference_adk_31b_mtp4_cache_control.py', PERF/'inference_adk_31b_mtp4_isolated_history.py',
        HERE/'MTP4_isolated_history_work_audit.py'}
    job = dict(old_job, label='adk-31b-MTP4-cached-isolated-history-20261019-v1', timeout_seconds=1000,
        command=[str(ROOT/'benchmarks/.venv/bin/python'), str(PERF/'inference_adk_admitted_campaign.py'),
            '--spec', str(path), '--output', '{output}'],
        source_sha256={str(p):sha(p) for p in sorted(sources)}, decision=decision)
    validate(job)
    manifest = HERE/'MTP4_cached_isolated_history_job_v2.json'
    save(manifest, job)
    save(HERE/'MTP4_cached_isolated_history_admission_decision_v2.json', dict(CPU_passed=True, original_public_canary_responses=8,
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
        save(HERE/'MTP4_cached_isolated_history_queue_admission_v2.json', dict(utc=datetime.now(timezone.utc).isoformat(), state=state,
            mem_available_bytes=available, Alex_free_bytes=shutil.disk_usage(prepared).free, existing_owners_preserved=True))
        subprocess.run([sys.executable, str(PERF/'gpu_queue.py'), 'enqueue', str(manifest)], check=True)
    print(json.dumps(dict(prepared=True, admitted=admit, label=job['label'])))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--admit', action='store_true')
    prepare(parser.parse_args().admit)
