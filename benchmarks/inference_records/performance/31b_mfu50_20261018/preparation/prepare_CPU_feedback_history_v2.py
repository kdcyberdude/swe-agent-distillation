"""Prepare one bounded native/CPU/native transport screen after the local proof."""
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
import inference_adk_31b_cpu_feedback_history as controller


def prepare(admit):
    local = HERE/'feedback_transport_closed_audit_v1.json'
    assert json.loads(local.read_text())['local_transport_qualified']
    quality = HERE/'cast_quality_coverage_complete_v1.json'
    assert json.loads(quality.read_text())['full_quality_qualified']
    output = Path('/tmp/31b-CPU-feedback-native-fixed-v2.log').read_text()
    native = json.loads(output.strip().splitlines()[-1])
    assert native['receive_failure_propagates'] and native['producer_dependency_order_passed']
    assert len(native['native_consumer_cases']) == 4
    assert native['mode_change_drains_inference_tensors_outside_model_context']
    native.update(checker_sha256=sha(HERE/'check_CPU_feedback_native.py'),
                  module_sha256=sha(PERF/'inference_31b_cpu_feedback.py'))
    save(HERE/'CPU_feedback_native_consumer_CPU_v2.json', native)
    test_output = Path('/tmp/31b-CPU-feedback-controller-v1.log').read_text()
    assert '3 passed' in test_output
    save(HERE/'CPU_feedback_controller_CPU_v1.json', dict(passed=True, cases=3, GPU_devices=0,
        output=test_output, source_sha256={str(p):sha(p) for p in (
            PERF/'inference_adk_31b_cpu_feedback_history.py', PERF/'test_inference_adk_31b_cpu_feedback_history.py')}))
    spec = json.loads((HERE/'natural_pipeline_spec_v1.json').read_text())
    prepared = Path('/alex/gemma_swe_artifacts/31b_mfu50_20261018/CPU_feedback_history_v2')
    prepared.mkdir(exist_ok=True)
    for name, digest in spec['prepared_sources_sha256'].items():
        source = Path(spec['prepared'])/name
        assert sha(source) == digest
        copy(source, prepared/name)
    old_bundle = Path(spec['scheduler_module']).parent
    bundle = prepared/'scheduler_bundle'
    bundle.mkdir(exist_ok=True)
    for source in old_bundle.glob('*.py'):
        copy(source, bundle/source.name)
    for key, value in list(spec.items()):
        if key.endswith('_module') and Path(value).parent == old_bundle:
            spec[key] = str(bundle/Path(value).name)
    module, driver = PERF/'inference_31b_cpu_feedback.py', PERF/'inference_adk_31b_cpu_feedback_history.py'
    copy(module, bundle/module.name)
    spec.update(prepared=str(prepared), campaign_driver=str(driver), campaign_driver_sha256=sha(driver),
                cpu_feedback_module=str(bundle/module.name), cpu_feedback_module_sha256=sha(module))
    spec['overrides']['port'] = 20753
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', 20753))
    failure = HERE/'CPU_feedback_phase_switch_root_cause_v1.json'
    assert json.loads(failure.read_text())['all_six_candidate_replies_frozen_exact']
    decision = (
        'V2 corrects the observed v1 phase-switch inference-tensor guard with one inference_mode decorator on the drain method; '
        'all6candidate replies in v1 had exact frozen probabilities/tokens, but final native phase never started. '
        'Original exit1, sources and failure remain. One new actual CPU inference-tensor regression passes before this rerun. '
        'Final target remains native31B QAT/BF16 SWE agents including long replies/useful near32K, '
        '>50% useful BF16/FP32-reference MFU600s/all10minutes/noqualityloss, phase speed/power/energy/DRAM/PCIe '
        'and whole-job time/energy. Original finite cast-policy quality now passes all1501/all1458; '
        'this does not qualify a changed transport. Prior native two-message calibration passed24 exact '
        'outputs and original local gates: M1024 pendingNCCL1.80006ms versus CPUGloo1.06934ms, same native '
        '170-block Marlin grid/no arithmetic changes. Need actual native feedback ordering and model '
        'numerics before any throughput or native-agent successor. One same-engine SERIAL native/CPU/native '
        'screen, original six retained SWE histories in each phase, natural2048/greedy42/top5/token/text/'
        'finish/5e-4/cache0/preempt0;18responses/max36864generatedtokens. Middle phase keeps historical '
        'isolated6 filename only; all phases have one HTTP request in flight and native singleton model batches. '
        'The private worker factory subclasses installed PPHandler, keeps six-slot queue/request generation '
        'counters/native abort filtering/native empty dispatches and six-step cadence. No MTP. Separate Gloo '
        'group only for original int64 IDs plus int32 sampled/rejected counts. Receivers post async CPU '
        'broadcasts without GPU spinning; at the original consumption slot wait actual CPU works, enqueue '
        'H2D copies then record and synchronize a CUDA event before native postprocess. Host buffers live '
        'through DMA. Last stage enqueues D2H after native sample completion; one bounded FIFO CPU thread '
        'waits its event and sends both messages in order, at most7outstanding sends. All errors propagate; '
        'group timeout30s/sendwait35s. Collective RPC drains prior transfers before changing phase; actual '
        'per-rank send/receive/consume counts must match. Native class/methods/device kernels unchanged; '
        'only private factory reference. Actual installed CPU consumer checks cover native queue rotation, '
        'all/partial aborts, nonsampled requests, failed receives and sender dependency order. Three controller '
        'CPU tests cover serial phases/counts/restoration/frozen failures. CPU checker wrong-package import '
        'failure retained; transport source was not reached. Same original QAT/BF16 activations+KV, TP1PP6DP1, '
        'layers12/12/8/9/7/12, 32K, maxseq6, .8VRAM, enginecapacity2048/effective1K, APCoff, V2/seven slots '
        'and castflags. First frozen failure stops subsequent phases; no retries/reselection. Full-phase '
        'and cold-model power/DRAM/PCIe preserved. Qualification requires18original frozen matches, '
        'correct native/CPU/native routing, exact feedback counts and matching singleton prefill/decode '
        'schedule, complete observer/source/device provenance. Short raw timings are not a600s gain. '
        'Expected400-550s,980spostready/1100scollectors/1300squeue bound,22CPU195GiBhost/Docker16CPU64GiB, '
        'exclusivephysical0-5/exclude6/FIFO preserves all liveowners. No default/system/hardware/firmware '
        'change or automatic GPU successor.')
    spec['contract'] = decision
    cache = controller.base.policy.base.contract(spec)
    sys.path.insert(0, str(prepared))
    loader = importlib.util.spec_from_file_location('cpu_feedback_launch_CPU', prepared/'benchmark.py')
    benchmark = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(benchmark)
    controller.configure(benchmark, spec, cache)
    benchmark.IMAGE = spec['image']
    config = benchmark.normalize(json.loads((prepared/'run-config.json').read_text())|spec['overrides'], prepared)
    private = prepared/'CPU_PRIVATE'
    private.mkdir(exist_ok=True)
    command = benchmark.docker_command(config, prepared, private, 'CPU_NO_ENGINE')
    assert config['vllm_extra_args'] == spec['overrides']['vllm_extra_args'] + [
        '--scheduler-cls', 'inference_31b_isolated_budget.IsolatedBudgetScheduler',
        '--worker-extension-cls', controller.EXTENSION]
    assert 'CUDA_VISIBLE_DEVICES='+','.join(spec['serving_gpu_uuids']) in command
    for key, value in controller.base.policy.POLICY.items():
        assert command.count(key+'='+value) == 1
    save(HERE/'CPU_feedback_frozen_launch_CPU_v2.json', dict(command=command, GPU_devices=0,
        model_startups=0, exact_original_policy_and_private_extension_verified=True))
    path = HERE/'CPU_feedback_history_spec_v2.json'
    save(path, spec)
    sources, pending = set(), [driver, module, PERF/'inference_adk_admitted_campaign.py']
    while pending:
        source = pending.pop()
        if source in sources:
            continue
        sources.add(source)
        for node in ast.walk(ast.parse(source.read_text())):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module] if isinstance(node, ast.ImportFrom) and node.module else []
            for name in names:
                dependency = PERF/(name.split('.')[0]+'.py')
                if dependency.exists():
                    pending.append(dependency)
    sources.update([path, local, quality, failure, Path(__file__).resolve(), PERF/'gpu_queue.py', ROOT/'benchmarks/gpu_setup/run.py',
        HERE/'CPU_feedback_native_consumer_CPU_v2.json', HERE/'CPU_feedback_controller_CPU_v1.json',
        HERE/'CPU_feedback_frozen_launch_CPU_v2.json', HERE/'check_CPU_feedback_native.py',
        PERF/'test_inference_adk_31b_cpu_feedback_history.py'])
    job = dict(label='adk-31b-CPU-feedback-history-20261019-v2', kind='performance', gpus=list(range(6)),
        cpu_threads=22, worker_threads=1, max_ram_gib=195, timeout_seconds=1300,
        command=[str(ROOT/'benchmarks/.venv/bin/python'), str(PERF/'inference_adk_admitted_campaign.py'),
                 '--spec', str(path), '--output', '{output}'],
        source_sha256={str(p):sha(p) for p in sorted(sources)}, decision=decision)
    validate(job)
    manifest = HERE/'CPU_feedback_history_job_v2.json'
    save(manifest, job)
    save(HERE/'CPU_feedback_history_admission_decision_v2.json', dict(CPU_passed=True,
        hard_bound_seconds=1300, model_numerics_pending=True, job_sha256=sha(manifest), decision=decision))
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
        save(HERE/'CPU_feedback_history_queue_admission_v2.json', dict(utc=datetime.now(timezone.utc).isoformat(),
            state=state, mem_available_bytes=available, Alex_free_bytes=shutil.disk_usage(prepared).free,
            existing_owners_preserved=True))
        subprocess.run([sys.executable, str(PERF/'gpu_queue.py'), 'enqueue', str(manifest)], check=True)
    print(json.dumps(dict(prepared=True, admitted=admit, label=job['label'])))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--admit', action='store_true')
    prepare(parser.parse_args().admit)
