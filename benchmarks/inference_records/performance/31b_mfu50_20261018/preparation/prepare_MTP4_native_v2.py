"""One-engine four-draft canary plus real-tool diagnostic, not promotion."""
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
import inference_adk_31b_mtp4_native as controller


def prepare(admit):
    prior = HERE/'MTP_local_bootstrap_closed_audit_v1.json'
    assert json.loads(prior.read_text())['initialization_and_native_MTP_proof_qualified']
    baseline = HERE/'native_warmed_closed_audit_v1.json'
    assert json.loads(baseline.read_text())['valid_600second_window']
    tests = Path('/tmp/31b-MTP4-native-CPU-v2.log').read_text()
    assert '6 passed' in tests
    constructor = HERE/'MTP4_local_config_installed_CPU_v1.json'
    proof = json.loads(constructor.read_text())
    assert proof['returncode'] == 0
    native = json.loads(proof['stdout'].strip().splitlines()[-1])
    assert native['full_native_four_draft_config_passed'] and native['exact_worker_create_path_passed']
    assert native['original_one_draft_guard_unchanged'] and native['GPU_devices'] == 0
    for source, digest in proof['source_sha256'].items(): assert sha(Path(source)) == digest
    failure = HERE/'MTP4_native_startup_root_cause_v1.json'
    assert json.loads(failure.read_text())['observed_responses'] == 0
    spec = json.loads((HERE/'MTP_local_bootstrap_spec_v1.json').read_text())
    prepared = Path('/alex/gemma_swe_artifacts/31b_mfu50_20261018/MTP4_native120_v2')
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
    scheduler = PERF/'inference_31b_mtp_history_budget.py'
    copy(scheduler, bundle/scheduler.name)
    for name in ('inference_31b_mtp4_local_config.py', 'inference_31b_mtp4_worker.py'):
        copy(PERF/name, bundle/name)
    driver = PERF/'inference_adk_31b_mtp4_native.py'
    spec.update(prepared=str(prepared), campaign_driver=str(driver), campaign_driver_sha256=sha(driver),
        MTP4_scheduler_module=str(bundle/scheduler.name), MTP4_scheduler_module_sha256=sha(scheduler))
    spec['overrides']['port'] = 20755
    with socket.socket() as probe: probe.bind(('127.0.0.1', 20755))
    decision = (
        'V2 fixes the observed one-token-only helper rejection before readiness/zeroresponses in v1. '
        'Preserve original v1 and original one-draft helper unchanged. DedicatedK4 helper retains every target/backend/verifier guard, '
        'and actual native VllmConfig plus exact worker create path pass onCPU. No fake SupportsPP, constructor-validation bypass or tolerance change. '
        'Final goal remains native31BQAT/BF16 SWE including long replies/useful near32K, >50% useful '
        'BF16/FP32-reference MFU600s/all10minutes/noqualityloss plus wholejob time/energy and prefill/'
        'generation/power/DRAM/PCIe. Warmed native600s is clean13.81-16.51%MFUbounds with51.17outputtokens/s, '
        'replymax2928 and actualpromptmax24918. Six HTTP requests are active through most of the closed '
        'warmup. Local CPUfeedback calibration helps prefill but does not address full decode cost. '
        'Existing official assistant localPP1/targetPP6 one-draft bootstrap passes8public-repeat cases; '
        'long-history cold native/MTP/native probability gate failed, including native-after negative '
        'control. Selected autotune configurations differ34of125common native cache keys. Preserve '
        'that entire failure and do not infer MTP quality loss or qualified speedup from it. '
        'Primary vLLM docs distinguish algorithmic speculative sampling correctness from finite-precision '
        'and logprob stability. No existing gate is relaxed here: new native4draft configuration must '
        'pass the original8public-repeat canary, first original-correct loss/cache/preemption/repeat '
        'token/text/finish/top5/5e-4 failure stops before any actor request. Original prompts/greedy42/'
        'natural512 caps/CASES85,408,340,831/two repeats, no forcedoutputs/answers/retries/reselection. '
        'Only after success, same engine runs120s original6lane realSWE tools/sampling/.2/top_p.95/'
        'no override seed/16Kmaxreply/4096thinking/32K/compaction24576/200toolcalls/800turns/129original '
        'tasks in originalorder atmostonce. This combines startup/canary/native measurement to avoid '
        'another cold model launch. Actual native proposal/verifier counters reset before actor phase '
        'and must be positive after; phase metrics include actual spec drafted/accepted counters. '
        'Four proposals use existing pinned Gemma4Speculator/standard RejectionSampler bodies, original '
        'target QAT/BF16activation+KV, official971265641B assistant snapshot96d4c8ca3cb38c107a8478587878124895d1e844, '
        'same localPP1 alias/original1024widehead/targetKVdonors58,58,58,59, targetTP1PP6DP1/partition '
        '12/12/8/9/7/12/.8VRAM/maxseq6/engine2048/effective1K/APCoff/V2/sevenslots/castpreservation1/otherflags0. '
        'Unchanged native AsyncScheduler handles speculation; guarded HistoryBudgetScheduler caps only '
        'the actual1024 token budget and records every step, including empties. Original request-isolation '
        'scheduler forbids speculation and is not bypassed or falsely labelled native. CPUfeedback '
        'and decodecoalescing are disabled; original native GPU feedback/draft messages stay. '
        'Six targeted CPU cases cover actualK4vsK1 contract, correct nested launch-mode order, and refusal to start actors after original '
        'public/repeat failures; unchanged earlier verifier/embedding/localconstructor tests retained. '
        'Actual frozen launch verifies assistant mount/localworker/nativebudget/caps/policy/config. '
        'No arithmetic/kernel change. All responses, first failures, native trajectories/task grades, '
        'source/image/device records and raw hardware/energy retained. Useful MFU credits original '
        'accepted API work only, never draft/rejected/padded work. Short native result requires '
        'independent work/power/DRAM/PCIe/protocol audit. No full1501/native task-quality/near32K/600s '
        'or matched speedup from this trial; existing fullcastquality does not qualifyMTP4. '
        'Expected350-550s,800squeuehardbound/660scounters afterreadiness,22CPU195GiBhost/Docker16CPU64GiB, '
        'exclusivephysical0-5/GPU6excluded/FIFO/liveownerspreserved. No new download/default/system/'
        'firmware/power change or automatic successor.')
    spec['contract'] = decision
    cache = controller.base.base.policy.base.contract(spec)
    sys.path.insert(0, str(prepared))
    loader = importlib.util.spec_from_file_location('MTP4_native_launch_CPU', prepared/'benchmark.py')
    benchmark = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(benchmark)
    controller.configure(benchmark, spec, cache)
    benchmark.IMAGE = spec['image']
    config = benchmark.normalize(json.loads((prepared/'run-config.json').read_text())|spec['overrides'], prepared)
    private = prepared/'CPU_PRIVATE'
    private.mkdir(exist_ok=True)
    command = benchmark.docker_command(config, prepared, private, 'CPU_NO_ENGINE')
    extra = config['vllm_extra_args']
    assert extra[extra.index('--worker-extension-cls')+1] == controller.EXTENSION
    assert extra[extra.index('--scheduler-cls')+1] == controller.SCHEDULER
    assert json.loads(extra[extra.index('--speculative-config')+1]) == dict(
        method='mtp', model='/assistant', num_speculative_tokens=4, quantization=None, rejection_sample_method='standard')
    assert 'type=bind,src='+spec['assistant_directory']+',dst=/assistant,readonly' in command
    assert 'CUDA_VISIBLE_DEVICES='+','.join(spec['serving_gpu_uuids']) in command
    assert config['max_output_tokens'] == 16384 and config['thinking_budget'] == 4096
    assert all(config[k] is None for k in ('temperature', 'top_p', 'seed'))
    assert json.loads((private/'request_pipeline_mode.json').read_text()) == dict(phase='MTP4_public_canary', isolated=False)
    for key, value in controller.base.base.policy.POLICY.items(): assert command.count(key+'='+value) == 1
    cpu = HERE/'MTP4_native_CPU_v2.json'
    save(cpu, dict(passed=True, cases=6, output=tests, command=command, GPU_devices=0, model_startups=0,
        source_sha256={str(p):sha(p) for p in (driver, PERF/'test_inference_adk_31b_mtp4_native.py', scheduler)},
        original_actor_sampling_and_canary_before_actor_verified=True))
    path = HERE/'MTP4_native_spec_v2.json'
    save(path, spec)
    sources, pending = set(), [driver, scheduler, PERF/'inference_adk_admitted_campaign.py',
        PERF/'inference_31b_mtp_local_worker.py', PERF/'inference_31b_mtp_worker.py', PERF/'inference_31b_mtp4_worker.py']
    while pending:
        source = pending.pop()
        if source in sources: continue
        sources.add(source)
        for node in ast.walk(ast.parse(source.read_text())):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module] if isinstance(node, ast.ImportFrom) and node.module else []
            for name in names:
                dependency = PERF/(name.split('.')[0]+'.py')
                if dependency.exists(): pending.append(dependency)
    sources.update([path, cpu, prior, baseline, constructor, failure, HERE/'probe_MTP4_local_config_CPU.py', Path(__file__).resolve(), PERF/'gpu_queue.py',
        PERF/'test_inference_adk_31b_mtp4_native.py', PERF/'test_inference_adk_31b_mtp_bootstrap.py',
        HERE/'MTP_QAT_assistant_download_receipt_v1.json', ROOT/'benchmarks/gpu_setup/run.py'])
    job = dict(label='adk-31b-MTP4-native120-20261019-v2', kind='performance', gpus=list(range(6)),
        cpu_threads=22, worker_threads=1, max_ram_gib=195, timeout_seconds=800,
        command=[str(ROOT/'benchmarks/.venv/bin/python'), str(PERF/'inference_adk_admitted_campaign.py'),
            '--spec', str(path), '--output', '{output}'], source_sha256={str(p):sha(p) for p in sorted(sources)}, decision=decision)
    validate(job)
    manifest = HERE/'MTP4_native_job_v2.json'
    save(manifest, job)
    save(HERE/'MTP4_native_admission_decision_v2.json', dict(CPU_passed=True, hard_bound_seconds=800,
        original_public_repeat_gates_required_before_native120=True, full_quality_pending=True,
        job_sha256=sha(manifest), decision=decision))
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
        save(HERE/'MTP4_native_queue_admission_v2.json', dict(utc=datetime.now(timezone.utc).isoformat(), state=state,
            mem_available_bytes=available, Alex_free_bytes=shutil.disk_usage(prepared).free, existing_owners_preserved=True))
        subprocess.run([sys.executable, str(PERF/'gpu_queue.py'), 'enqueue', str(manifest)], check=True)
    print(json.dumps(dict(prepared=True, admitted=admit, label=job['label'])))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--admit', action='store_true')
    prepare(parser.parse_args().admit)
