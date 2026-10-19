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
    installed = HERE/'MTP4_lanes12_waiting_first_installed_CPU_v1.json'
    proof = json.loads(installed.read_text())
    assert proof['returncode'] == 0
    for source, digest in proof['source_sha256'].items(): assert sha(Path(source)) == digest
    checks = json.loads(proof['stdout'].strip().splitlines()[-1])
    assert checks['native_forward_and_failure_propagation_passed'] and checks['native_KV_observer_passed']
    assert checks['seeded_roots_match_actual_native_AOT_load_paths']
    assert checks['actual_native_scheduler_seven_dispatches'] == [1024]*7
    assert checks['waiting_first_admits_seven_without_changing_native_KV_or_dispatch']
    tests = json.loads((HERE/'MTP4_lanes12_launch_CPU_v1.json').read_text())['tests']
    assert '4 passed' in tests
    cache_proof = HERE/'MTP4_cache_control_closed_audit_v1.json'
    assert json.loads(cache_proof.read_text())['controlled_cache_effect_qualified']
    reference = HERE.parent/'MTP4_cached_isolated_history_v2/run/natural_pipeline/serial_before.json'
    old_job = json.loads((HERE/'MTP4_CPU_feedback_history_job_v2.json').read_text())
    for source, digest in old_job['source_sha256'].items(): assert sha(Path(source)) == digest
    spec = json.loads((HERE/'MTP4_CPU_feedback_history_spec_v2.json').read_text())
    prepared = Path('/alex/gemma_swe_artifacts/31b_mfu50_20261018/MTP4_lanes12_v4')
    prepared.mkdir(exist_ok=True)
    for name, digest in spec['prepared_sources_sha256'].items():
        source = Path(spec['prepared'])/name
        assert sha(source) == digest
        copy(source, prepared/name)
    old_bundle = Path(spec['scheduler_module']).parent
    bundle = prepared/'scheduler_bundle'
    bundle.mkdir(exist_ok=True)
    for source in old_bundle.glob('*.py'): copy(source, bundle/source.name)
    for name in ('inference_31b_mtp4_lanes12.py', 'inference_31b_mtp4_choice_cache.py', 'inference_31b_waiting_first.py'):
        copy(PERF/name, bundle/name)
    for key, value in list(spec.items()):
        if key.endswith('_module') and Path(value).parent == old_bundle:
            spec[key] = str(bundle/Path(value).name)
    driver = PERF/'inference_adk_31b_mtp4_lanes12.py'
    spec.update(prepared=str(prepared), campaign_driver=str(driver), campaign_driver_sha256=sha(driver),
        cache_pinned_frozen_reference=str(reference), cache_pinned_frozen_reference_sha256=sha(reference),
        effective_native_request_slots=12, effective_native_token_capacity=2048, native_scheduled_token_capacity=1024)
    spec['overrides']['port'] = 20767
    with socket.socket() as probe: probe.bind(('127.0.0.1', 20767))
    decision = (
        'One prospective12lane native SWE occupancy screen, not a warmed milestone. '
        'Best native600 is33.8855-36.8418%MFU, long4124reply/32066context; MTP fullquality pending. '
        'Closed matched CPUfeedback screen gains only1.0901x, native12020.24-28.38%; do not '
        'spend another900s blindly. Reused oldnonMTP32step trace has5prefill/27decode passes '
        'and nonNCCL kernel unions28.34-37.29% of capture, not proof of idle or currentMTP limit. '
        'Test more independent real native work while preserving singleton model shapes. '
        'Initial physical1K attempt failedGSM831 before actors. All124active cached kernel bodies '
        'match old bodies, but lowered sizehints generated new keys, so originalA130 did not pin '
        'those choices. Keep original2048 allocation/compile hints with12request slots, and use '
        'supported native --max-num-scheduled-tokens1024 for the unchanged actual1K dispatch. '
        'Preserve the native14336 conservative globalinflight reservation; no native KV bound patch. '
        'V2 passes8public/18frozen/6retained crossconfiguration comparisons but native120 is '
        '15.69-30.13%MFU with atmost6running and8waiting; do not run warmed unchanged. '
        'Native running-first singleton admission starves new queued requests while existing '
        'requests can consume the single batch. Installed actual native CPU comparison with '
        'observed26114block pool,12requests and8193/31489token prompts admits1old vs7candidate '
        'requests after seven1024token dispatches. Candidate relocates the unchanged native '
        'waiting-admission block and its two local preamble statements before the running '
        'loop under the exact fullnative source SHA and both existing singleton loop guards. '
        'Native allocator/caps/preemption/async virtual placeholders/eligibility/feedback remain; '
        'failed new admission falls through to running work in the same scheduler call. '
        'Private scope excludes LoRA/encoder models. This CPU proof is not a GPU gain or '
        'whole-runtime protocol proof. Original all8/18/cross6/geometry0preempt gates remain. '
        'Native KV startup/runtime gates, grouping, BF16,32K and preemption checks stay intact. '
        'The conditional1K pool projection is not claimed for this2K compile-capacity variant. '
        'Actual native scheduler CPU construction and seven1024token dispatches prove its '
        'existing budget bound; this does not prove GPU memory fit. Capture actual KV spec/pool. '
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
        'method identity, seven real native1K dispatches/14336 conservative reservation and '
        'KVobserver. No GPU cache-consumption proof. '
        'Only after allgates,120s original129task order atmostonce,12 independent native lanes '
        'with original samplingtemp.2/top_p.95/no seedoverride/16Koutput/thinking4096/32K/'
        'compaction24576/200tools/800turns. Measure accepted API usefulFLOPs bounds, fullwall '
        'prefill/generation, reply/context distribution, sixboardpower/energy/DRAM/PCIe and '
        'wholecold time/energy. No draft/rejected/padding credit. No single-request latency, '
        'matched actorquality/gain, full1501/no-loss,600s/allminutes50% or servicepromotion '
        'claim. Expected400-650s,1000squeuehardbound, original660spostready counters,22CPU/'
        '195GiBhost, servingDocker16CPU64GiB, all0-5exclusive/GPU6excluded/FIFO/existingowners '
        'preserved. Completion filesystem event only; queue checks at admission/completion/failure.')
    disk_budget = HERE/'MTP4_lanes12_owned_disk_budget_CPU_v1.json'
    disk = json.loads(disk_budget.read_text())
    assert disk['largest_observed_allocated_bytes'] < 2*2**30
    assert disk['prospective_new_run_disk_allowance_bytes'] == 4*2**30
    assert disk['admission_free_space_floor_bytes'] == 16*2**30
    decision += (' Firstv3 preparation stopped at a cloned50GiB disk preflight with22GiB free; '
        'it was never enqueued. Read-only complete sizes of four closed runs, including rootowned '
        'caches/temp, are0.65/0.80/1.34/0.78GiB. This existing-weight bounded run has a4GiB '
        'planning allowance and16GiB admission floor, leaving12GiB after that allowance. '
        'No weight download/copy or artifact cleanup. All numerical and quality gates unchanged.')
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
    assert extra[extra.index('--max-num-batched-tokens')+1] == '2048'
    assert extra[extra.index('--max-num-scheduled-tokens')+1] == '1024'
    assert extra[extra.index('--scheduler-cls')+1] == controller.SCHEDULER
    assert extra[extra.index('--worker-extension-cls')+1] == controller.EXTENSION
    assert config['max_output_tokens'] == 16384 and config['thinking_budget'] == 4096
    assert all(config[k] is None for k in ('temperature', 'top_p', 'seed'))
    assert 'CUDA_VISIBLE_DEVICES='+','.join(spec['serving_gpu_uuids']) in command
    assert 'GEMMA31B_KERNEL_CHOICE_INPUT_SHA256='+sha(private/'kernel_choice_input.json') in command
    for key, value in controller.mtp.base.base.policy.POLICY.items(): assert command.count(key+'='+value) == 1
    cpu = HERE/'MTP4_lanes12_launch_CPU_v4.json'
    save(cpu, dict(passed=True, GPU_devices=0, model_startups=0, tests=tests, command=command, installed_proof=str(installed)))
    path = HERE/'MTP4_lanes12_spec_v4.json'
    save(path, spec)
    sources = set(map(Path, old_job['source_sha256'])) | {driver, installed, reference, cache_proof, cpu, path,
        Path(__file__).resolve(), HERE/'probe_MTP4_lanes12_CPU.py', HERE/'MTP4_native_KV_pool_conditional_CPU_v3.json',
        HERE/'cast_pipeline_cadence_CPU_v1.json', PERF/'inference_31b_mtp4_lanes12.py',
        HERE/'MTP4_lanes12_closed_audit_v1.json', HERE/'MTP4_lanes12_compile_hint_diagnosis_CPU_v1.json',
        HERE/'MTP4_lanes12_closed_audit_v2.json', HERE/'MTP4_lanes12_native_completed_window_recovery_v1.json',
        PERF/'inference_31b_waiting_first.py',
        disk_budget, HERE/'MTP4_lanes12_v3_first_admission_failure_v1.json',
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
    job = dict(old_job, label='adk-31b-MTP4-lanes12-20261019-v4', timeout_seconds=1000,
        command=[str(ROOT/'benchmarks/.venv/bin/python'), str(PERF/'inference_adk_admitted_campaign.py'),
            '--spec', str(path), '--output', '{output}'],
        source_sha256={str(p): sha(p) for p in sorted(sources)}, decision=decision)
    validate(job)
    manifest = HERE/'MTP4_lanes12_job_v4.json'
    save(manifest, job)
    save(HERE/'MTP4_lanes12_admission_decision_v4.json', dict(CPU_passed=True, original_public_responses=8,
        frozen_responses=18, retained_cross_configuration_responses=6, native_seconds=120,
        hard_bound_seconds=1000, job_sha256=sha(manifest), decision=decision))
    if admit:
        state = json.loads(subprocess.check_output([sys.executable, str(PERF/'gpu_queue.py'), 'status'], text=True))
        age = (datetime.now(timezone.utc)-datetime.fromisoformat(state['utc'])).total_seconds()
        assert -2 <= age <= 30 and not state['paused'] and not state['sensing_error'] and not state['orphaned_jobs']
        assert 'gpu_queue.py' in Path('/proc', str(state['daemon_pid']), 'cmdline').read_bytes().decode()
        assert job['label'] not in state['running']+state['pending'] and shutil.disk_usage(prepared).free > disk['admission_free_space_floor_bytes']
        assert 'rw' in subprocess.check_output(['findmnt', '-no', 'OPTIONS', '/alex'], text=True).strip().split(',')
        available = int(next(l.split()[1] for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')))*1024
        assert available > 30*2**30
        for label in state['running']:
            launch = json.loads((ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/label/'launch.json').read_text())
            assert Path('/proc', str(launch['pid'])).exists()
        save(HERE/'MTP4_lanes12_queue_admission_v4.json', dict(utc=datetime.now(timezone.utc).isoformat(), state=state,
            mem_available_bytes=available, Alex_free_bytes=shutil.disk_usage(prepared).free, existing_owners_preserved=True))
        subprocess.run([sys.executable, str(PERF/'gpu_queue.py'), 'enqueue', str(manifest)], check=True)
    print(json.dumps(dict(prepared=True, admitted=admit, label=job['label'])))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--admit', action='store_true')
    prepare(parser.parse_args().admit)
