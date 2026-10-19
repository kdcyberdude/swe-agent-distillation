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
import inference_adk_31b_mtp4_cpu_feedback_history as controller


def prepare(admit):
    cache_proof = HERE/'MTP4_cache_control_closed_audit_v1.json'
    assert json.loads(cache_proof.read_text())['controlled_cache_effect_qualified']
    isolated_proof = HERE/'MTP4_cached_isolated_history_closed_audit_v2.json'
    assert json.loads(isolated_proof.read_text())['short_isolated_MTP4_history_qualified']
    transport_proof = HERE/'MTP4_CPU_feedback_native_consumer_CPU_v1.json'
    transport = json.loads(transport_proof.read_text())
    assert transport['returncode'] == 0
    native_transport = json.loads(transport['stdout'].splitlines()[-1])
    assert native_transport['three_message_FIFO_and_D2H_order_passed'] and native_transport['mode_change_drains_all_three_inference_tensors']
    for source, digest in transport['source_sha256'].items(): assert sha(Path(source)) == digest
    previous = HERE/'MTP4_native_closed_audit_v2.json'
    result = json.loads(previous.read_text())
    assert result['short_native_MTP4_diagnostic_qualified'] and result['public_repeat_completed_passed']
    baseline = HERE/'native_warmed_closed_audit_v1.json'
    assert json.loads(baseline.read_text())['valid_600second_window']
    tests = Path('/tmp/31b-MTP4-CPU-feedback-history-CPU-v2.log').read_text()
    assert '7 passed' in tests
    audit_tests = Path('/tmp/31b-MTP4-CPU-feedback-audit-CPU-v1.log').read_text()
    assert '4 passed' in audit_tests
    old_job = json.loads((HERE/'MTP4_native_job_v2.json').read_text())
    for source, digest in old_job['source_sha256'].items(): assert sha(Path(source)) == digest
    spec = json.loads((HERE/'MTP4_native_spec_v2.json').read_text())
    prepared = Path('/alex/gemma_swe_artifacts/31b_mfu50_20261018/MTP4_CPU_feedback_history_v1')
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
    for name in ('inference_31b_cpu_feedback.py','inference_31b_mtp4_cpu_feedback.py'):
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
    driver = PERF/'inference_adk_31b_mtp4_cpu_feedback_history.py'
    spec.update(prepared=str(prepared), campaign_driver=str(driver), campaign_driver_sha256=sha(driver))
    seed_receipt = HERE/'MTP4_cold_canary_autotune_comparison_CPU_v1.json'
    spec.update(cache_control_receipt=str(seed_receipt),cache_control_receipt_sha256=sha(seed_receipt),cache_control_phase='A1')
    spec['overrides']['port'] = 20762
    with socket.socket() as probe: probe.bind(('127.0.0.1', 20762))
    decision = (
        'Bounded private nativeMTP4 three-message CPUfeedback test with no arithmetic/precision change. '
        'The fixedA130cached singleton screen passes original8public/repeat+all18frozen replies, '
        'sameprefillchunks/nativeMTP/runtime/counter/power/geometry, at1.09578x matchedserial gain. '
        'PredeclaredA/B/A controls reproduce source outputs and isolate the earlier340regression '
        'to cached native kernel choices. Reuse validatedA130 in newprivatecaches; keep all failures. '
        'Existing nonMTP CPUfeedback preserves18frozen replies but serialgain0.99791x; local real '
        'pending-collective calibration improves native1KMarlin1.80006ms to1.06934ms, not a whole '
        'model gain. MTP adds a third draft-ID message; dedicated adapter inherits native abort/'
        'generation/queue/draft updates and screened sample/count CPUpath, with one FIFO sender, '
        'three CPUreceives, H2Dready event after allcopies and pinned-buffer lifetime protection. '
        'Installed actual native consumer CPUcases preserve allthree buffers and draft updates '
        'for normal/freed/partial/nonsampled requests; failedthirdreceive propagates, D2H/FIFO '
        'order and inference-tensor RPCdrain pass. No modified verifier, token proposal or model '
        'kernel. Seven controller/snapshot CPUcases include oneRPC for sixconcurrent calls and '
        'no actors after frozenfailure; four independent auditcases reject missingdrafts or changed '
        'cachedchoices despite validchecksums. Oneengine must pass unchanged8originalpublic/repeat '
        'checks before18exact frozen realhistories, natural2048/greedy42/top5/5e-4/token/text/finish/'
        'cache0/preempt0. Allthree phases use6concurrent singletonrequests: native/CPU/native; '
        'historical serial filenames stay but no serial/concurrency confound. RPCswitches onceper '
        'phase underthreadlock and drain pendingtransfers; allfive receivers must consume every '
        'sample/count/draft transfer. Firstloss/repeat/frozen/protocolfailure stops beforeactors. '
        'Only after allgates pass, sameengine enablesCPUfeedback for120s original6lane SWE tools/'
        'samplingtemp.2/top_p.95/no seedoverride/16Koutput/4096thinking/32K/compaction24576/'
        '200tools/800turns/129originaltasks atmostonce in originalorder. Native before/after '
        'witnesses resetMTPcounters, verify actualCPU transferdeltas, cacheA130 snapshots, zero '
        'preemptions and original QAT/BF16/TP1PP6DP1/officialassistant/localPP1/embeddingalias/'
        'ownhead/KVdonors/standardverifier/layers12,12,8,9,7,12/.8VRAM/maxseq6/2048capacity/'
        'actual1K/APCoff/V2/sevenslots/castpreserve1/otherflags0. Actor usefulFLOPs credit accepted '
        'API work only, never drafts/rejected/padding. Audit fixed120s workbounds, prefill/output/'
        'boardpower/DRAM/PCIe/device/collector/wholecold energy. Combining gate+shortnative saves '
        'another coldlaunch; cheaper existing data cannot establish actual third-message GPU '
        'protocol or native performance. No new full1501/no-loss/taskquality/600s50%/matched '
        'wholejob gain from thisdiagnostic. Expected400-650s/1000squeuebound/660spostreadycounters/'
        '22CPU195GiBhost/Docker16CPU64GiB/exclusive0-5/GPU6excluded/FIFO/liveownerspreserved. '
        'Completion event only, no default/system/hardware change or automatic successor.')
    spec['contract'] = decision
    cache = controller.mtp.base.base.policy.base.contract(spec)
    sys.path.insert(0, str(prepared))
    loader = importlib.util.spec_from_file_location('MTP4_CPU_feedback_history_launch_CPU', prepared/'benchmark.py')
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
    assert extra[extra.index('--worker-extension-cls')+1] == controller.EXTENSION
    assert extra[extra.index('--scheduler-cls')+1] == controller.base.base.SCHEDULER
    assert config['max_output_tokens'] == 16384 and config['thinking_budget'] == 4096
    assert all(config[k] is None for k in ('temperature', 'top_p', 'seed'))
    assert 'CUDA_VISIBLE_DEVICES='+','.join(spec['serving_gpu_uuids']) in command
    assert len(json.loads((private/'cache_control_seed.json').read_text())) == 130
    assert json.loads((private/'request_pipeline_mode.json').read_text()) == dict(phase='MTP4_public_canary', isolated=False)
    for key, value in controller.mtp.base.base.policy.POLICY.items(): assert command.count(key+'='+value) == 1
    cpu = HERE/'MTP4_CPU_feedback_history_CPU_v2.json'
    save(cpu, dict(passed=True, cases=7, output=tests, command=command, GPU_devices=0, model_startups=0,
        original_MTP4_and_frozen_histories_preserved=True, installed_CPU_proof=str(proof_path), auditor_CPU_output=audit_tests))
    path = HERE/'MTP4_CPU_feedback_history_spec_v2.json'
    save(path, spec)
    sources = set(map(Path, old_job['source_sha256'])) | {driver, cpu, path, previous, baseline,
        Path(__file__).resolve(), PERF/'inference_adk_31b_native_warmed.py',
        PERF/'inference_adk_quality_counter_budget.py', PERF/'test_inference_adk_31b_mtp4_cpu_feedback_history.py',
        HERE/'MTP4_CPU_feedback_history_work_audit.py', HERE/'audit_MTP4_CPU_feedback_history.py', proof_path,
        PERF/'inference_31b_mtp4_isolated.py', HERE/'probe_MTP4_isolated_scheduler_CPU.py',
        HERE/'audit_cast_mixed_history.py', HERE/'audit_natural_pipeline.py', HERE/'audit_long_context_v2.py',
        HERE/'test_MTP4_isolated_history_audit.py', cache_proof, seed_receipt,
        PERF/'inference_adk_31b_mtp4_cache_control.py', PERF/'inference_adk_31b_mtp4_isolated_history.py',
        HERE/'MTP4_isolated_history_work_audit.py', isolated_proof, transport_proof,
        HERE/'MTP4_CPU_frozen_audit.py', HERE/'MTP4_CPU_native_audit.py', HERE/'test_MTP4_CPU_feedback_audit.py',
        PERF/'inference_31b_cpu_feedback.py',PERF/'inference_31b_mtp4_cpu_feedback.py',
        PERF/'inference_adk_31b_mtp4_cached_isolated_history.py'}
    pending = [p for p in sources if p.parent == PERF and p.suffix == '.py']
    seen = set()
    import ast
    while pending:
        source = pending.pop()
        if source in seen: continue
        seen.add(source)
        for node in ast.walk(ast.parse(source.read_text())):
            names = [a.name for a in node.names] if isinstance(node,ast.Import) else [node.module] if isinstance(node,ast.ImportFrom) and node.module else []
            for name in names:
                dependency = PERF/(name.split('.')[0]+'.py')
                if dependency.exists():
                    sources.add(dependency)
                    if dependency not in seen: pending.append(dependency)
    job = dict(old_job, label='adk-31b-MTP4-CPU-feedback-history-20261019-v1', timeout_seconds=1000,
        command=[str(ROOT/'benchmarks/.venv/bin/python'), str(PERF/'inference_adk_admitted_campaign.py'),
            '--spec', str(path), '--output', '{output}'],
        source_sha256={str(p):sha(p) for p in sorted(sources)}, decision=decision)
    validate(job)
    manifest = HERE/'MTP4_CPU_feedback_history_job_v2.json'
    save(manifest, job)
    save(HERE/'MTP4_CPU_feedback_history_admission_decision_v2.json', dict(CPU_passed=True, original_public_canary_responses=8,
        frozen_history_responses=18, gated_native_seconds=120, hard_bound_seconds=1000, job_sha256=sha(manifest), decision=decision))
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
        save(HERE/'MTP4_CPU_feedback_history_queue_admission_v2.json', dict(utc=datetime.now(timezone.utc).isoformat(), state=state,
            mem_available_bytes=available, Alex_free_bytes=shutil.disk_usage(prepared).free, existing_owners_preserved=True))
        subprocess.run([sys.executable, str(PERF/'gpu_queue.py'), 'enqueue', str(manifest)], check=True)
    print(json.dumps(dict(prepared=True, admitted=admit, label=job['label'])))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--admit', action='store_true')
    prepare(parser.parse_args().admit)
