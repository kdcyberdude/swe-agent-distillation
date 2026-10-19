"""Prepare one bounded MTP4 CUDA trace instead of an unsupported long performance run."""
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
import inference_adk_31b_mtp4_decode_profile as controller


def prepare(admit):
    previous = HERE/'MTP4_lanes12_closed_audit_v4.json'
    prior = json.loads(previous.read_text())
    assert prior['short_native_lanes12_qualified'] and prior['maximum_actual_native_running_requests'] == 12
    proof_path = HERE/'MTP4_profile_installed_CPU_v1.json'
    proof = json.loads(proof_path.read_text())
    assert proof['returncode'] == 0
    for source,digest in proof['source_sha256'].items(): assert sha(Path(source)) == digest
    checks = json.loads(proof['stdout'].strip().splitlines()[-1])
    assert checks['six_balanced_NVTX_ranges'] and checks['proposal_argument_identity_passed'] and checks['proposal_failure_passed']
    old_job = json.loads((HERE/'MTP4_lanes12_job_v4.json').read_text())
    for source,digest in old_job['source_sha256'].items(): assert sha(Path(source)) == digest
    spec = json.loads((HERE/'MTP4_lanes12_spec_v4.json').read_text())
    trace = json.loads((HERE/'cast_decode_profile_spec_v1.json').read_text())
    spec.update({k:trace[k] for k in ('nsys_root','nsys_launcher_sha256')})
    assert sha(Path(spec['nsys_root'])/'bin/nsys') == spec['nsys_launcher_sha256']
    old_run = Path(prior['run'])
    steps = [json.loads(l) for l in (old_run/'request_pipeline_steps.jsonl').read_text().splitlines()]
    phase = [r for r in steps if r['phase'] == 'isolated6' and r['total_tokens']]
    assert len(phase) >= 288 and all(r['total_tokens'] == 5 for r in phase[256:288])
    prepared = Path('/alex/gemma_swe_artifacts/31b_mfu50_20261018/MTP4_decode_profile_v1')
    prepared.mkdir(exist_ok=True)
    for name,digest in spec['prepared_sources_sha256'].items():
        source = Path(spec['prepared'])/name
        assert sha(source) == digest
        copy(source,prepared/name)
    old_bundle = Path(spec['scheduler_module']).parent
    bundle = prepared/'scheduler_bundle'
    bundle.mkdir(exist_ok=True)
    for source in old_bundle.glob('*.py'): copy(source,bundle/source.name)
    copy(PERF/'inference_31b_mtp4_profile_worker.py',bundle/'inference_31b_mtp4_profile_worker.py')
    for key,value in list(spec.items()):
        if key.endswith('_module') and Path(value).parent == old_bundle:
            spec[key] = str(bundle/Path(value).name)
    driver = PERF/'inference_adk_31b_mtp4_decode_profile.py'
    spec.update(prepared=str(prepared),campaign_driver=str(driver),campaign_driver_sha256=sha(driver))
    spec['overrides']['port'] = 20768
    with socket.socket() as probe: probe.bind(('127.0.0.1',20768))
    decision = (
        'One bounded nativeMTP4 CUDA/NVTX trace, no native actor campaign. Waiting-first12slot '
        'screen passes all8public/18frozen/6retained comparisons and admits12actual residents, '
        'but native120 MFU12.43-26.09%,2186.6prefill/84.78outputtok/s does not justify another '
        '900s warmed run. Frozen concurrent6 wall improves29.039 to26.332s with identical '
        'outputs; dynamic actor histories are not matched causal performance evidence. '
        'Reuse the closed nonMTP trace only for its scope; current MTP4 target logits and '
        'four proposal forwards were not timed there. Retain nativeQAT/BF16/castpreserve1/'
        'allotherflags0/standardMTP4/officialassistant/localPP1/embeddingalias/ownhead/KVdonors/'
        'TP1PP6DP1/partition12,12,8,9,7,12/.8VRAM/12slots/native1Kdispatch/2Kcompilebuffers/'
        '14336nativeKVreservation/APCoff/V2/sevenslots/waitingfirst/nativeGPUfeedback/cacheA130. '
        'NVTX-only target/assistant compute_logits and proposal wrappers delegate original '
        'methods, inspect shapes without data reads or tensor changes, and skip markers '
        'inside compiler tracing. Installed CPU two nativehead identity cases, two original '
        'head failures, proposal argument/failure checks and six balanced ranges pass. '
        'Original8public/repeat and18serial/concurrent6/serial realhistories, natural2048/'
        'greedy42/top5/5e-4/token/text/finish/cache0/preempt0, plus original retained6cross '
        'comparisons must pass. Stop firstfailure, preserve all outputs/failed gates. '
        'Existing native profiler protocol starts before the first concurrent call and '
        'stops before serial-after; delay256/max32/ignorefrontend/cudaProfilerApi/Nsight '
        'node graph tracing unchanged. Prior actual closed dispatches256-287 are all5query '
        'decode; actual trace annotations/API/process correlation must establish coverage. '
        'Record targethead/proposal/assistanthead costs and kernels, pipeline cadence, '
        'power/DRAM/PCIe, source/image/devices/cleanup and wholecold energy. Profiling '
        'overhead is diagnostic; no new speedup/MFU/quality/taskquality/near32K/600s claim. '
        'Expected250-400s/1000souterbound/original660spostready collectors/22CPU195GiBhost/'
        'Docker16CPU64GiB/exclusive0-5/GPU6excluded/FIFO/owners preserved. Same4GiBplanning '
        'disk allowance/16GiBfreefloor, resident weights, no download/copy/cleanup. Queue '
        'checks admission/completion/failure and local completion filesystem event only.')
    spec['contract'] = decision
    cache = controller.base.mtp.base.base.policy.base.contract(spec)
    sys.path.insert(0,str(prepared))
    loader = importlib.util.spec_from_file_location('MTP4_decode_profile_launch_CPU',prepared/'benchmark.py')
    benchmark = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(benchmark)
    controller.configure(benchmark,spec,cache)
    benchmark.IMAGE = spec['image']
    config = benchmark.normalize(json.loads((prepared/'run-config.json').read_text())|spec['overrides'],prepared)
    private = prepared/'CPU_PRIVATE'
    private.mkdir(exist_ok=True)
    command = benchmark.docker_command(config,prepared,private,'CPU_NO_ENGINE')
    extra = config['vllm_extra_args']
    assert config.get('measurement_warmup_seconds',0) == 0
    assert extra[extra.index('--max-num-seqs')+1] == '12'
    assert extra[extra.index('--max-num-batched-tokens')+1] == '2048'
    assert extra[extra.index('--max-num-scheduled-tokens')+1] == '1024'
    assert extra[extra.index('--worker-extension-cls')+1] == controller.EXTENSION
    assert json.loads(extra[extra.index('--profiler-config')+1]) == controller.PROFILER
    assert '--entrypoint' in command and command[command.index('--entrypoint')+1] == '/nsys/bin/nsys'
    assert '--capture-range=cudaProfilerApi' in command and '--cuda-graph-trace=node' in command
    assert 'CUDA_VISIBLE_DEVICES='+','.join(spec['serving_gpu_uuids']) in command
    cpu = HERE/'MTP4_decode_profile_launch_CPU_v1.json'
    save(cpu,dict(passed=True,CPU_only=True,GPU_devices=0,model_startups=0,command=command,observer_proof=str(proof_path),
        prior_nonempty_phase_steps=len(phase),prior_next32_query_counts=[r['total_tokens'] for r in phase[256:288]]))
    path = HERE/'MTP4_decode_profile_spec_v1.json'
    save(path,spec)
    sources = set(map(Path,old_job['source_sha256'])) | {driver,path,cpu,previous,proof_path,Path(__file__).resolve(),
        HERE/'probe_MTP4_profile_CPU.py',PERF/'inference_31b_mtp4_profile_worker.py',HERE/'audit_MTP4_decode_profile.py',
        HERE/'MTP4_decode_profile_canary_audit.py'}
    pending,seen = [driver],set()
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
    job = dict(old_job,label='adk-31b-MTP4-decode-profile-20261019-v1',timeout_seconds=1000,
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(PERF/'inference_adk_admitted_campaign.py'),
            '--spec',str(path),'--output','{output}'],source_sha256={str(p):sha(p) for p in sorted(sources)},decision=decision)
    validate(job)
    manifest = HERE/'MTP4_decode_profile_job_v1.json'
    save(manifest,job)
    save(HERE/'MTP4_decode_profile_admission_decision_v1.json',dict(CPU_passed=True,original_public_responses=8,
        frozen_responses=18,retained_cross_configuration_responses=6,max_profile_iterations=32,
        hard_bound_seconds=1000,job_sha256=sha(manifest),decision=decision))
    if admit:
        state = json.loads(subprocess.check_output([sys.executable,str(PERF/'gpu_queue.py'),'status'],text=True))
        age = (datetime.now(timezone.utc)-datetime.fromisoformat(state['utc'])).total_seconds()
        assert -2 <= age <= 30 and not state['paused'] and not state['sensing_error'] and not state['orphaned_jobs']
        assert 'gpu_queue.py' in Path('/proc',str(state['daemon_pid']),'cmdline').read_bytes().decode()
        assert job['label'] not in state['running']+state['pending'] and shutil.disk_usage(prepared).free > 16*2**30
        assert 'rw' in subprocess.check_output(['findmnt','-no','OPTIONS','/alex'],text=True).strip().split(',')
        available = int(next(l.split()[1] for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')))*1024
        assert available > 30*2**30
        for label in state['running']:
            launch = json.loads((ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/label/'launch.json').read_text())
            assert Path('/proc',str(launch['pid'])).exists()
        save(HERE/'MTP4_decode_profile_queue_admission_v1.json',dict(utc=datetime.now(timezone.utc).isoformat(),state=state,
            mem_available_bytes=available,Alex_free_bytes=shutil.disk_usage(prepared).free,existing_owners_preserved=True))
        subprocess.run([sys.executable,str(PERF/'gpu_queue.py'),'enqueue',str(manifest)],check=True)
    print(json.dumps(dict(prepared=True,admitted=admit,label=job['label'])))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--admit',action='store_true')
    prepare(parser.parse_args().admit)
