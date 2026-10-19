"""Freeze one bounded A/B/A cold-cache diagnostic after an observed public loss."""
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
import inference_adk_31b_mtp4_cache_control as controller


def build():
    prior = HERE/'MTP4_isolated_history_closed_audit_v2.json'
    loss = json.loads(prior.read_text())
    assert loss['completed_responses'] == 3 and loss['native_correct_candidate_incorrect'] == [dict(dataset='gsm8k', index=340)]
    proof = HERE/'MTP4_cache_loader_installed_CPU_v1.json'
    native = json.loads(proof.read_text())
    assert native['returncode'] == 0
    parsed = json.loads(native['stdout'].splitlines()[-1])
    assert parsed['source_rows_checked'] == 260 and parsed['hash_mismatch_rejected']
    for source, digest in native['source_sha256'].items(): assert sha(Path(source)) == digest
    tests = Path('/tmp/31b-MTP4-cache-control-CPU-v1.log').read_text()
    audit_tests = Path('/tmp/31b-MTP4-cache-control-audit-CPU-v1.log').read_text()
    assert '3 passed' in tests and '4 passed' in audit_tests
    old_job = json.loads((HERE/'MTP4_isolated_history_job_v2.json').read_text())
    for source, digest in old_job['source_sha256'].items(): assert sha(Path(source)) == digest
    spec = json.loads((HERE/'MTP4_isolated_history_spec_v2.json').read_text())
    prepared = Path('/alex/gemma_swe_artifacts/31b_mfu50_20261018/MTP4_cache_control_v1')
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
    driver = PERF/'inference_adk_31b_mtp4_cache_control.py'
    cache = HERE/'MTP4_cold_canary_autotune_comparison_CPU_v1.json'
    spec.update(prepared=str(prepared), campaign_driver=str(driver), campaign_driver_sha256=sha(driver),
        cache_control_receipt=str(cache), cache_control_receipt_sha256=sha(cache),
        cache_control_ports=dict(A1=20758, B=20759, A2=20760))
    for port in spec['cache_control_ports'].values():
        with socket.socket() as probe: probe.bind(('127.0.0.1', port))
    decision = (
        'Diagnose the actual original-correct GSM340 loss before further performance work. '
        'The failed three-response cold trial never enabled request isolation; identical original '
        'greedy42/512 inputs show prefill LP differences from position0 and a0.25margin becoming '
        'a tie at generated123 before wrong6 versus original4. Existing passing/failing MTP4 caches '
        'share130native keys/configs hashes, with40 selected choices different. Correlation is insufficient. '
        'Predeclare three cold engines A1/B/A2 using all130 selected configs from the first successful '
        'MTP4 engine(A) and the original failed engine(B); A2 is a planned independent repeat, not '
        'retry-until-pass. Copy only JSON cache metadata into new private run caches; original caches '
        'and all failures stay immutable. The installed native loader restores all260 records and '
        'rejects a wrong configs hash. No validation/kernel-body/precision/policy/verifier change. '
        'Each engine uses original8public/repeat canaries and stops at its first loss/repeat failure. '
        'A1/A2 failures stop the experiment. B canary failure is a preserved negative control before '
        'the predeclared A2; no native actors run. Require original QAT target/official assistant/BF16 '
        'KV+activations/standardverifier/localPP1/TP1PP6DP1/layers12,12,8,9,7,12/.8VRAM/maxseq6/'
        '2048capacity/actual1K/APCoff/V2/sevenslots/castpreserve1/otherflags0. Original singleton '
        'scheduler stays in nativefalse mode. Same130 native config keys, private paths and final '
        'selected choices are independently checked. Require A1/A2 to match both each other and '
        'the originalA first responses, B to match originalB first responses, token/text/finish/'
        'top5/5e-4 unchanged. Regrade original public labels outside model prompts; no reference '
        'answer, continuation, tolerance relaxation or failure deletion. Capture all six board/'
        'DRAM/PCIe/device/native-runtime/source/collector and whole-job energy evidence. A cache '
        'effect is not an identified first internal operation or full1501/native task-quality/'
        '600s50% qualification. Existing MTP4 native600 is33.89-36.84% with useful32066context and '
        '4124reply but remains unqualified for quality. Three controller/four auditor CPU tests '
        'pass. Expected500-800s/1350squeuehardbound/350seachchild+boundedcleanup,22CPU195GiBhost/'
        'Docker16CPU64GiB/exclusive0-5/GPU6excluded/FIFO/liveownerspreserved. Completion event '
        'only; no routine GPU polling, default/system/hardware change or automatic successor.')
    spec['contract'] = decision
    configured = controller.phase_spec(spec, 'A1')
    contract = controller.mtp.base.base.policy.base.contract(configured)
    sys.path.insert(0, str(prepared))
    loader = importlib.util.spec_from_file_location('MTP4_cache_control_launch_CPU', prepared/'benchmark.py')
    benchmark = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(benchmark)
    controller.configure(benchmark, configured, contract)
    benchmark.IMAGE = spec['image']
    config = benchmark.normalize(json.loads((prepared/'run-config.json').read_text())|configured['overrides'], prepared)
    private = prepared/'CPU_PRIVATE'
    private.mkdir(exist_ok=True)
    command = benchmark.docker_command(config, prepared, private, 'CPU_NO_ENGINE')
    args = config['vllm_extra_args']
    assert args[args.index('--scheduler-cls')+1] == controller.isolated.SCHEDULER
    assert args[args.index('--worker-extension-cls')+1] == controller.mtp.EXTENSION
    assert json.loads(args[args.index('--speculative-config')+1])['num_speculative_tokens'] == 4
    assert 'CUDA_VISIBLE_DEVICES='+','.join(spec['serving_gpu_uuids']) in command
    assert 'VLLM_CACHE_ROOT=/kaggle/working/cache/vllm' in command
    assert len(json.loads((private/'cache_control_seed.json').read_text())) == 130
    assert json.loads((private/'request_pipeline_mode.json').read_text()) == dict(phase='MTP4_public_canary', isolated=False)
    for key, value in controller.mtp.base.base.policy.POLICY.items(): assert command.count(key+'='+value) == 1
    cpu = HERE/'MTP4_cache_control_CPU_v1.json'
    save(cpu, dict(passed=True, controller_output=tests, auditor_output=audit_tests,
        native_cache_loader_receipt=str(proof), command=command, private_seeded_configs=130,
        GPU_devices=0, model_startups=0))
    path = HERE/'MTP4_cache_control_spec_v1.json'
    save(path, spec)
    extra = [driver, cpu, path, prior, cache, proof, Path(__file__).resolve(),
        HERE/'MTP4_cache_canary_audit.py', HERE/'audit_MTP4_cache_control.py',
        HERE/'test_MTP4_cache_control_audit.py', HERE/'probe_MTP4_cache_loader_CPU.py',
        PERF/'test_inference_adk_31b_mtp4_cache_control.py', HERE/'audit_cast_quality.py',
        HERE/'audit_partition.py', HERE/'MTP4_canary_first_output_divergence_CPU_v1.json',
        HERE/'MTP4_warmed_closed_audit_v2.json']
    sources = set(map(Path, old_job['source_sha256'])) | set(extra)
    job = dict(old_job, label='adk-31b-MTP4-cache-control-20261019-v1', timeout_seconds=1350,
        command=[str(ROOT/'benchmarks/.venv/bin/python'), str(PERF/'inference_adk_admitted_campaign.py'),
            '--spec', str(path), '--output', '{output}'],
        source_sha256={str(p):sha(p) for p in sorted(sources)}, decision=decision)
    validate(job)
    manifest = HERE/'MTP4_cache_control_job_v1.json'
    save(manifest, job)
    save(HERE/'MTP4_cache_control_admission_decision_v1.json', dict(CPU_passed=True,
        cold_phases=['A1','B','A2'], hard_bound_seconds=1350, job_sha256=sha(manifest), decision=decision))
    return job


def prepare(admit):
    manifest = HERE/'MTP4_cache_control_job_v1.json'
    job = json.loads(manifest.read_text()) if manifest.exists() else build()
    for source, digest in job['source_sha256'].items(): assert sha(Path(source)) == digest
    validate(job)
    if admit:
        state = json.loads(subprocess.check_output([sys.executable, str(PERF/'gpu_queue.py'), 'status'], text=True))
        age = (datetime.now(timezone.utc)-datetime.fromisoformat(state['utc'])).total_seconds()
        assert -2 <= age <= 30 and not state['paused'] and not state['sensing_error'] and not state['orphaned_jobs']
        assert 'gpu_queue.py' in Path('/proc', str(state['daemon_pid']), 'cmdline').read_bytes().decode()
        assert job['label'] not in state['running']+state['pending']
        assert shutil.disk_usage('/alex').free > 50*2**30
        assert 'rw' in subprocess.check_output(['findmnt','-no','OPTIONS','/alex'],text=True).strip().split(',')
        available = int(next(l.split()[1] for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')))*1024
        assert available > 30*2**30
        for label in state['running']:
            launch = json.loads((ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/label/'launch.json').read_text())
            assert Path('/proc', str(launch['pid'])).exists()
        save(HERE/'MTP4_cache_control_queue_admission_v1.json', dict(utc=datetime.now(timezone.utc).isoformat(),
            state=state, mem_available_bytes=available, existing_owners_preserved=True))
        subprocess.run([sys.executable,str(PERF/'gpu_queue.py'),'enqueue',str(manifest)],check=True)
    print(json.dumps(dict(prepared=True, admitted=admit, label=job['label'])))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--admit', action='store_true')
    prepare(parser.parse_args().admit)
