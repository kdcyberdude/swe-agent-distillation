"""Freeze one120s native six-agent diagnostic; no default serving changes."""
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
import inference_adk_31b_native_parallel as controller


def prepare(admit):
    spec = json.loads((HERE/'natural_pipeline_spec_v1.json').read_text())
    proof = HERE/'natural_pipeline_completed_response_recovery_v1.json'; evidence = json.loads(proof.read_text())
    assert evidence['independent_frozen_natural_history_evidence_passed'] and not evidence['original_run_qualified']
    assert evidence['original_exit_code'] == 1 and evidence['conservative_gain'] > 1.1
    for name, digest in evidence['source_sha256'].items():
        assert sha(Path(name)) == digest
    prepared = Path('/alex/gemma_swe_artifacts/31b_mfu50_20261018/native_parallel120_v1'); prepared.mkdir(exist_ok=True)
    for name, digest in spec['prepared_sources_sha256'].items():
        source = Path(spec['prepared'])/name; assert sha(source) == digest; copy(source, prepared/name)
    bundle = prepared/'scheduler_bundle'; bundle.mkdir(exist_ok=True)
    for key in ('scheduler_module', 'partition_witness_module', 'budget_scheduler_module', 'policy_witness_module', 'isolated_budget_module'):
        source = Path(spec[key]); target = bundle/source.name; copy(source, target); spec[key] = str(target)
    for name in ('inference_31b_policy_witness.py', 'inference_adk_qat_attention_probe.py'):
        copy(PERF/name, bundle/name)
    driver = PERF/'inference_adk_31b_native_parallel.py'
    spec.update(prepared=str(prepared), campaign_driver=str(driver), campaign_driver_sha256=sha(driver),
        natural_pipeline_audit=str(proof), natural_pipeline_audit_sha256=sha(proof))
    spec['overrides']['port'] = 20452
    with socket.socket() as probe: probe.bind(('127.0.0.1', 20452))
    spec['contract'] = (
        'User final acceptance is native agent/SWE including long replies. One120s six-agent real-tool diagnostic, '
        'original129 selected tasks admitted once in original order across available lanes, unmodified native worker/runtime/'
        'task inputs/official grader/actor sampling/defaulttemperature.2/top_p.95/thinking4096/maxoutput16384/'
        '32Kcontext/24576compaction/max200toolcalls/max800turns. No forced output or cap reduction; '
        'no generated patch fed into another task. In-flight workers own their original timeout cleanup. '
        'Same official31BQAT/BF16activation+KV/TP1PP6DP1/canonical0-5/partition12,12,8,9,7,12/.8/maxseq6/'
        '2048capacity/effective1K/APCoff/V2/seven slots/cast-preservation1/otherinvarianceflags0. '
        'Singleton native model batches and fair rotation overlap independent actors; no math kernel or precision changes. '
        'Actual policy/layers/owners before/after, every step, original provider/tokenization/usage/trajectories/patches/'
        'task grades retained; raw postready power/DRAM/PCIe and separate whole cold-model time/energy. '
        'Prerequisite18 natural history replies identical across serial/concurrent/serial, including1282tokenreply; '
        'observed1.34134x gain,9.65153% concurrent usefulMFU. Original job remains exit1 due missing summaryfield; '
        'independent completed-response recovery preserves missing collector-exit receipt and does not qualify whole run. '
        'Corrected summary now passes5 CPU tests through actual native observer finally/three closures. '
        'Native six-lane controller has8 CPU tests for six actual overlapping task calls, fixed identity/no late '
        'admission and rejection of unbound/insufficient/numerically failed evidence. '
        'This120s screen asks whether continuous real agents reduce the fixed replay tail/empty pipeline. '
        'It is cheaper than600s plus full quality; stop/inspect errors before any successor. '
        'Original1501/all1458 no-loss and native task-quality obligations remain; serial540-case sweep does not '
        'automatically certify this scheduling policy. No600s milestone or service promotion. '
        '600s queuehardbound including coldstartup/120s realtools/timeoutgrace/counterexport; expected300-450s. '
        '22CPU195GiBhost/Docker16CPU64GiB/exclusiveGPUs0-5/GPU6excluded. FIFO after live owners, no automatic successor.')
    cache = controller.pipeline.policy.base.contract(spec)
    sys.path.insert(0, str(prepared))
    loader = importlib.util.spec_from_file_location('native_parallel_CPU', prepared/'benchmark.py')
    benchmark = importlib.util.module_from_spec(loader); loader.loader.exec_module(benchmark)
    controller.pipeline.configure(benchmark, spec, cache); benchmark.IMAGE = spec['image']
    config = benchmark.normalize(json.loads((prepared/'run-config.json').read_text()) | spec['overrides'], prepared)
    private = prepared/'CPU_PRIVATE'; private.mkdir(exist_ok=True)
    command = benchmark.docker_command(config, prepared, private, 'CPU_NO_ENGINE')
    assert config['max_output_tokens'] == 16384 and config['thinking_budget'] == 4096
    assert config['temperature'] is None and config['top_p'] is None and config['seed'] is None
    assert (config['tensor_parallel'],config['pipeline_parallel'],config['data_parallel']) == (1,6,1)
    assert config['vllm_extra_args'] == spec['overrides']['vllm_extra_args']+['--scheduler-cls',
        'inference_31b_isolated_budget.IsolatedBudgetScheduler', '--worker-extension-cls', controller.pipeline.policy.EXTENSION]
    assert str(bundle)+':/request_pipeline:ro' in command and 'CUDA_VISIBLE_DEVICES='+','.join(spec['serving_gpu_uuids']) in command
    for key, value in controller.pipeline.policy.POLICY.items(): assert command.count(key+'='+value) == 1
    assert subprocess.check_output(['docker','image','inspect','-f','{{.Id}}',spec['image']],text=True).strip() == spec['image_id']
    cpu = HERE/'native_parallel_CPU_v1.json'
    save(cpu, dict(passed=True, native_controller_CPU_tests=8, actual_observer_cleanup_CPU_tests=5,
        unchanged_installed_scheduler_CPU_proof_sha256=sha(HERE/'natural_pipeline_installed_CPU_v2.json'),
        actual_frozen_launch_checked=True, command=command, model_startups=0, GPU_devices=0,
        source_sha256={str(p):sha(p) for p in (driver, PERF/'test_inference_adk_31b_native_parallel.py',
            PERF/'inference_adk_31b_natural_pipeline.py', PERF/'test_inference_adk_31b_natural_pipeline.py')}))
    path = HERE/'native_parallel_spec_v1.json'; save(path, spec)
    sources = set(); pending = [driver, PERF/'inference_adk_admitted_campaign.py']
    while pending:
        source = pending.pop()
        if source in sources: continue
        sources.add(source)
        for node in ast.walk(ast.parse(source.read_text())):
            modules = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module] if isinstance(node, ast.ImportFrom) and node.module else []
            for module in modules:
                dependency = PERF/(module.split('.')[0]+'.py')
                if dependency.exists(): pending.append(dependency)
    sources.update((path, cpu, proof, Path(__file__).resolve(), HERE/'recover_natural_pipeline.py',
        HERE/'native_SWE_long_reply_acceptance_v1.json', PERF/'test_inference_adk_31b_native_parallel.py',
        PERF/'test_inference_adk_31b_natural_pipeline.py', PERF/'gpu_queue.py', ROOT/'benchmarks/gpu_setup/run.py'))
    job = dict(label='adk-31b-native-parallel120-20261018-v1', kind='performance', gpus=list(range(6)),
        cpu_threads=22, worker_threads=1, max_ram_gib=195, timeout_seconds=600,
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(PERF/'inference_adk_admitted_campaign.py'),'--spec',str(path),'--output','{output}'],
        source_sha256={str(p):sha(p) for p in sorted(sources)}, decision=spec['contract'])
    validate(job); manifest = HERE/'native_parallel_job_v1.json'; save(manifest, job)
    save(HERE/'native_parallel_admission_decision_v1.json',dict(CPU_passed=True,hard_bound_seconds=600,
        measurement_seconds=120,real_native_actors=True,diagnostic_only=True,spec_sha256=sha(path),
        job_sha256=sha(manifest),decision=spec['contract']))
    if admit:
        state = json.loads(subprocess.check_output([sys.executable,str(PERF/'gpu_queue.py'),'status'],text=True))
        age = (datetime.now(timezone.utc)-datetime.fromisoformat(state['utc'])).total_seconds()
        assert -2 <= age <= 30 and not state['paused'] and not state['sensing_error'] and not state['orphaned_jobs']
        assert 'gpu_queue.py' in Path(f'/proc/{state["daemon_pid"]}/cmdline').read_bytes().decode()
        assert job['label'] not in state['running']+state['pending']
        assert shutil.disk_usage(prepared).free > 50*2**30
        assert 'rw' in subprocess.check_output(['findmnt','-no','OPTIONS','/alex'],text=True).strip().split(',')
        available = int(next(l.split()[1] for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')))*1024
        assert available > 30*2**30
        save(HERE/'native_parallel_queue_admission_v1.json',dict(utc=datetime.now(timezone.utc).isoformat(),state=state,
            Alex_free_bytes=shutil.disk_usage(prepared).free,mem_available_bytes=available,existing_owners_preserved=True))
        subprocess.run([sys.executable,str(PERF/'gpu_queue.py'),'enqueue',str(manifest)],check=True)
    print(json.dumps(dict(prepared=True,admitted=admit,label=job['label'],source_pins=len(sources))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--admit',action='store_true')
    prepare(parser.parse_args().admit)
