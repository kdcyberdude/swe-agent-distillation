"""Prepare one bounded native12-lane singleton-capacity screen."""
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
import inference_adk_31b_mtp4_lanes12 as controller


def prepare(admit):
    installed = HERE/'MTP4_lanes12_installed_CPU_v3.json'
    proof = json.loads(installed.read_text())
    assert proof['returncode'] == 0
    for source, digest in proof['source_sha256'].items(): assert sha(Path(source)) == digest
    checks = json.loads(proof['stdout'].strip().splitlines()[-1])
    assert checks['native_forward_and_failure_propagation_passed'] and checks['native_KV_observer_passed']
    assert checks['seeded_roots_match_actual_native_AOT_load_paths']
    tests = Path('/tmp/31b-MTP4-lanes12-controller-CPU-v1.log').read_text()
    assert '4 passed' in tests
    cache_proof = HERE/'MTP4_cache_control_closed_audit_v1.json'
    assert json.loads(cache_proof.read_text())['controlled_cache_effect_qualified']
    reference = HERE.parent/'MTP4_cached_isolated_history_v2/run/natural_pipeline/serial_before.json'
    old_job = json.loads((HERE/'MTP4_CPU_feedback_history_job_v2.json').read_text())
    for source, digest in old_job['source_sha256'].items(): assert sha(Path(source)) == digest
    spec = json.loads((HERE/'MTP4_CPU_feedback_history_spec_v2.json').read_text())
    prepared = Path('/alex/gemma_swe_artifacts/31b_mfu50_20261018/MTP4_lanes12_v1')
    prepared.mkdir(exist_ok=True)
    for name, digest in spec['prepared_sources_sha256'].items():
        source = Path(spec['prepared'])/name
        assert sha(source) == digest
        copy(source, prepared/name)
    old_bundle = Path(spec['scheduler_module']).parent
    bundle = prepared/'scheduler_bundle'
    bundle.mkdir(exist_ok=True)
    for source in old_bundle.glob('*.py'): copy(source, bundle/source.name)
    for name in ('inference_31b_mtp4_lanes12.py', 'inference_31b_mtp4_choice_cache.py'):
        copy(PERF/name, bundle/name)
    for key, value in list(spec.items()):
        if key.endswith('_module') and Path(value).parent == old_bundle:
            spec[key] = str(bundle/Path(value).name)
    driver = PERF/'inference_adk_31b_mtp4_lanes12.py'
    spec.update(prepared=str(prepared), campaign_driver=str(driver), campaign_driver_sha256=sha(driver),
        cache_pinned_frozen_reference=str(reference), cache_pinned_frozen_reference_sha256=sha(reference),
        effective_native_request_slots=12, effective_native_token_capacity=1024)
    spec['overrides']['port'] = 20764
    with socket.socket() as probe: probe.bind(('127.0.0.1', 20764))
    decision = (
        'One prospective12lane native SWE occupancy screen, not a warmed milestone. '
        'Best native600 is33.8855-36.8418%MFU, long4124reply/32066context; MTP fullquality pending. '
        'Closed matched CPUfeedback screen gains only1.0901x, native12020.24-28.38%; do not '
        'spend another900s blindly. Reused oldnonMTP32step trace has5prefill/27decode passes '
        'and nonNCCL kernel unions28.34-37.29% of capture, not proof of idle or currentMTP limit. '
        'Test more independent real native work while preserving singleton model shapes. '
        'Native engine capacity becomes1024, matching the existing actual1K dispatch bound; '
        'request slots12 and unchanged seven PP6 batches give true7168 globalinflight tokens. '
        'Native KV startup/runtime gates, grouping, BF16,32K and preemption checks stay intact. '
        'Conditional native hybrid CPU pool at16.15GiB perrank grows5.67 to9.22x32K capacity; '
        'this is not observed VRAM or permission to bypass admission. Capture actual KV spec/pool. '
        'Original8public/repeat then18frozen serial/concurrent-singleton6/serial gates, including '
        'exact retained cacheA crossconfiguration6reply token/text/finish/top5/5e-4 comparison '
        'before actors; stop firstfailure, retain allfirstresponses and failures. Native MTP4 '
        'standardverifier/officialassistant/localPP1/embeddingalias/ownhead/KVdonors remain. '
        'Validated original125target+5assistant nativecachedchoices are seeded before native '
        'AOT compilation into newly computed private config roots, preserving original content '
        'filenames/configs_hash/native cache parser. Do not substitute compiled programs, change '
        'hashfactors, ignore compatibility or overwrite originals. Retain finalselected choices. '
        'CPU4cases verify twelve real concurrent lanes, no actors after numericalfailure, '
        'selectedchoice drift rejection and path containment. Installed CPU proves original '
        'forward methods/call delegation/failurepropagation, native async placeholder/eligibility '
        'method identity, seven/7168 constructor and KVobserver. No GPU cache-consumption proof. '
        'Only after allgates,120s original129task order atmostonce,12 independent native lanes '
        'with original samplingtemp.2/top_p.95/no seedoverride/16Koutput/thinking4096/32K/'
        'compaction24576/200tools/800turns. Measure accepted API usefulFLOPs bounds, fullwall '
        'prefill/generation, reply/context distribution, sixboardpower/energy/DRAM/PCIe and '
        'wholecold time/energy. No draft/rejected/padding credit. No single-request latency, '
        'matched actorquality/gain, full1501/no-loss,600s/allminutes50% or servicepromotion '
        'claim. Expected400-650s,1000squeuehardbound, original660spostready counters,22CPU/'
        '195GiBhost, servingDocker16CPU64GiB, all0-5exclusive/GPU6excluded/FIFO/existingowners '
        'preserved. Completion filesystem event only; queue checks at admission/completion/failure.')
    spec['contract'] = decision
    cache = controller.mtp.base.base.policy.base.contract(spec)
    sys.path.insert(0, str(prepared))
    loader = importlib.util.spec_from_file_location('MTP4_lanes12_launch_CPU', prepared/'benchmark.py')
    benchmark = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(benchmark)
    controller.configure(benchmark, spec, cache)
    benchmark.IMAGE = spec['image']
    config = benchmark.normalize(json.loads((prepared/'run-config.json').read_text())|spec['overrides'], prepared)
    private = prepared/'CPU_PRIVATE'
    private.mkdir(exist_ok=True)
    command = benchmark.docker_command(config, prepared, private, 'CPU_NO_ENGINE')
    extra = config['vllm_extra_args']
    assert extra[extra.index('--max-num-seqs')+1] == '12'
    assert extra[extra.index('--max-num-batched-tokens')+1] == '1024'
    assert extra[extra.index('--scheduler-cls')+1] == controller.SCHEDULER
    assert extra[extra.index('--worker-extension-cls')+1] == controller.EXTENSION
    assert config['max_output_tokens'] == 16384 and config['thinking_budget'] == 4096
    assert all(config[k] is None for k in ('temperature', 'top_p', 'seed'))
    assert 'CUDA_VISIBLE_DEVICES='+','.join(spec['serving_gpu_uuids']) in command
    assert 'GEMMA31B_KERNEL_CHOICE_INPUT_SHA256='+sha(private/'kernel_choice_input.json') in command
    for key, value in controller.mtp.base.base.policy.POLICY.items(): assert command.count(key+'='+value) == 1
    cpu = HERE/'MTP4_lanes12_launch_CPU_v1.json'
    save(cpu, dict(passed=True, GPU_devices=0, model_startups=0, tests=tests, command=command, installed_proof=str(installed)))
    path = HERE/'MTP4_lanes12_spec_v1.json'
    save(path, spec)
    sources = set(map(Path, old_job['source_sha256'])) | {driver, installed, reference, cache_proof, cpu, path,
        Path(__file__).resolve(), HERE/'probe_MTP4_lanes12_CPU.py', HERE/'MTP4_native_KV_pool_conditional_CPU_v3.json',
        HERE/'cast_pipeline_cadence_CPU_v1.json', PERF/'inference_31b_mtp4_lanes12.py',
        HERE/'audit_MTP4_lanes12.py', HERE/'MTP4_lanes12_canary_audit.py', HERE/'MTP4_lanes12_native_audit.py',
        PERF/'inference_31b_mtp4_choice_cache.py', PERF/'test_inference_adk_31b_mtp4_lanes12.py'}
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
    job = dict(old_job, label='adk-31b-MTP4-lanes12-20261019-v1', timeout_seconds=1000,
        command=[str(ROOT/'benchmarks/.venv/bin/python'), str(PERF/'inference_adk_admitted_campaign.py'),
            '--spec', str(path), '--output', '{output}'],
        source_sha256={str(p): sha(p) for p in sorted(sources)}, decision=decision)
    validate(job)
    manifest = HERE/'MTP4_lanes12_job_v1.json'
    save(manifest, job)
    save(HERE/'MTP4_lanes12_admission_decision_v1.json', dict(CPU_passed=True, original_public_responses=8,
        frozen_responses=18, retained_cross_configuration_responses=6, native_seconds=120,
        hard_bound_seconds=1000, job_sha256=sha(manifest), decision=decision))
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
        save(HERE/'MTP4_lanes12_queue_admission_v1.json', dict(utc=datetime.now(timezone.utc).isoformat(), state=state,
            mem_available_bytes=available, Alex_free_bytes=shutil.disk_usage(prepared).free, existing_owners_preserved=True))
        subprocess.run([sys.executable, str(PERF/'gpu_queue.py'), 'enqueue', str(manifest)], check=True)
    print(json.dumps(dict(prepared=True, admitted=admit, label=job['label'])))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--admit', action='store_true')
    prepare(parser.parse_args().admit)
