"""Freeze, CPU-check and optionally admit one natural real-history diagnostic."""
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
import inference_adk_31b_natural_pipeline as controller


def prepare(admit):
    spec = json.loads((HERE/'cast_budget_spec_v1.json').read_text())
    prepared = Path('/alex/gemma_swe_artifacts/31b_mfu50_20261018/natural_pipeline_v1')
    prepared.mkdir(exist_ok=True)
    for relative, digest in spec['prepared_sources_sha256'].items():
        source = Path(spec['prepared'])/relative
        assert sha(source) == digest
        copy(source, prepared/relative)
    bundle = prepared/'scheduler_bundle'; bundle.mkdir(exist_ok=True)
    for key in ('scheduler_module', 'partition_witness_module', 'budget_scheduler_module', 'policy_witness_module'):
        source = Path(spec[key]); target = bundle/source.name; copy(source, target); spec[key] = str(target)
    for name in ('inference_31b_policy_witness.py', 'inference_adk_qat_attention_probe.py', 'inference_31b_isolated_budget.py'):
        copy(PERF/name, bundle/name)
    driver = PERF/'inference_adk_31b_natural_pipeline.py'
    spec.update(prepared=str(prepared), campaign_driver=str(driver), campaign_driver_sha256=sha(driver),
        isolated_budget_module=str(bundle/'inference_31b_isolated_budget.py'),
        isolated_budget_module_sha256=sha(bundle/'inference_31b_isolated_budget.py'),
        data='/alex/gemma_swe_artifacts/mirage_inference_20261015/tool_replay_large_v1.json',
        data_sha256='5a6eaa6b1140a4dd2d470b5c5d6ee25aec679f777a7ba051d5a74c98393c3e49')
    spec['overrides']['port'] = 20450
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', 20450))
    spec['contract'] = (
        'Native agent/SWE including long replies is the user-selected final acceptance workload. '
        'This cheaper diagnostic replays six immutable first-turn actual actor histories,4101..26698 prompttokens, '
        'serial/native1K then concurrent6/single-request-model-batches1K then serial/native1K. '
        'Original replay natural2048 cap/greedy42/top5/5e-4;18responses,max36864generatedtokens. '
        'No forcedminimum/ignoreEOS/padding/reference continuation, no generated output fed into retained later histories. '
        'SameQAT/BF16activation+KV/TP1PP6DP1/partition12,12,8,9,7,12/canonicalUUIDs0-5/.8/maxseq6/32K/'
        '2048capacity/APCoff/V2/seven slots/cast-preservation1/otherinvarianceflags0. '
        'Prospective scheduler composes the alreadyreviewed one-request AST admission and fair rotation with the1Kbudget; '
        'native KV/result/dependency semantics unchanged. Effective1K capacity restored even on exception. '
        'Stop before successor phase on frozen token/text/finish/top5/logprob/cache/preemption failure; retain partial bytes. '
        'All six request replies in an already dispatched batch finish; no retry or preferred response selection. '
        'Nine CPU regressions cover natural stopping, actual6HTTP overlap, finite cache/preemption/numerical gates, '
        'error budget restoration and unsupported geometry. Actual installed native schedule hash must import unchanged. '
        'Actual policy/placement/worker mapping before/after, every scheduler step, postready1100s power/DRAM/PCIe, '
        'separate cold-model energy. Report short full-phase useful MFU, wall throughput, summed server phase rates and counters. '
        'No excluded warmup or600s qualification. Original real actor acceptance retains temperature.2/top_p.95/'
        'max_completion_tokens16384/thinkingbudget4096, actual tools/compaction and closed-loop dynamic histories. '
        'This does not qualify actor correctness or transfer the51.31prefill-only result to long replies. '
        'Bound1300s including startup,22CPU195GiBhost/Docker16CPU64GiB,exclusiveGPUs0-5/GPU6excluded. '
        'Expected400-1000s from two serial natural replays plus overlap; worst natural outputs may exhaust bound and remain incomplete. '
        '980s postready phase admission deadline, finish in-flight natural responses; hard queue bound remains authoritative. '
        'Older2K/default-policy isolated short gain cannot answer the new1K/cast policy long-output question. '
        'Shared FIFO preserves live quality and unrelated priority owners; no automatic successor or hardware changes.')
    cache = controller.policy.base.contract(spec); prompts = controller.histories(spec)
    sys.path.insert(0, str(prepared))
    loader = importlib.util.spec_from_file_location('natural_pipeline_CPU', prepared/'benchmark.py')
    benchmark = importlib.util.module_from_spec(loader); loader.loader.exec_module(benchmark)
    controller.configure(benchmark, spec, cache); benchmark.IMAGE = spec['image']
    config = benchmark.normalize(json.loads((prepared/'run-config.json').read_text()) | spec['overrides'], prepared)
    private = prepared/'CPU_PRIVATE'; private.mkdir(exist_ok=True)
    command = benchmark.docker_command(config, prepared, private, 'CPU_NO_ENGINE')
    assert config['vllm_extra_args'] == spec['overrides']['vllm_extra_args']+[
        '--scheduler-cls', 'inference_31b_isolated_budget.IsolatedBudgetScheduler', '--worker-extension-cls', controller.policy.EXTENSION]
    assert 'CUDA_VISIBLE_DEVICES='+','.join(spec['serving_gpu_uuids']) in command
    assert 'VLLM_PP_LAYER_PARTITION=12,12,8,9,7,12' in command
    assert str(bundle)+':/request_pipeline:ro' in command
    for key, value in controller.policy.POLICY.items():
        assert command.count(key+'='+value) == 1
    assert subprocess.check_output(['docker', 'image', 'inspect', '-f', '{{.Id}}', spec['image']], text=True).strip() == spec['image_id']
    installed = subprocess.run(['docker', 'run', '--rm', '--network', 'none', '--read-only', '--cpus', '1', '--memory', '2g',
        '--tmpfs', '/tmp:rw,size=256m',
        '-e', 'NVIDIA_VISIBLE_DEVICES=void', '-e', 'CUDA_VISIBLE_DEVICES=', '-e', 'OMP_NUM_THREADS=1',
        '-e', 'PYTHONDONTWRITEBYTECODE=1', '-e', 'PYTHONPATH=/request_pipeline',
        '-v', str(bundle)+':/request_pipeline:ro', '--entrypoint', '/usr/bin/python3', spec['image_id'], '-B', '-c',
        'import json;import inference_31b_isolated_budget as p;from inference_31b_request_pipeline import NATIVE_SCHEDULE_SHA256;'
        'print(json.dumps(dict(native_schedule_sha256=NATIVE_SCHEDULE_SHA256,isolated_function=callable(p.ISOLATED_SCHEDULE))))'],
        capture_output=True, text=True, timeout=60)
    installed_path = HERE/'natural_pipeline_installed_CPU_v2.json'
    save(installed_path, dict(returncode=installed.returncode, stdout=installed.stdout, stderr=installed.stderr))
    assert installed.returncode == 0, 'Preserve installed CPU failure; do not launch a model'
    cpu = HERE/'natural_pipeline_CPU_v1.json'
    save(cpu, dict(passed=True, CPU_regressions=9, actual_frozen_Docker_launch_checked=True,
        command=command, prompt_tokens=list(map(len, prompts)), model_startups=0, GPU_devices=0,
        source_sha256={str(p):sha(p) for p in (driver, PERF/'inference_31b_isolated_budget.py',
            PERF/'test_inference_31b_isolated_budget.py', PERF/'test_inference_adk_31b_natural_pipeline.py')}))
    path = HERE/'natural_pipeline_spec_v1.json'; save(path, spec)
    sources = set(); pending = [driver, PERF/'inference_adk_admitted_campaign.py', PERF/'inference_31b_isolated_budget.py']
    while pending:
        source = pending.pop()
        if source in sources:
            continue
        sources.add(source)
        for node in ast.walk(ast.parse(source.read_text())):
            modules = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module] if isinstance(node, ast.ImportFrom) and node.module else []
            for module in modules:
                dependency = PERF/(module.split('.')[0]+'.py')
                if dependency.exists():
                    pending.append(dependency)
    sources.update((path, cpu, installed_path, HERE/'natural_pipeline_installed_CPU_v1.json', Path(__file__).resolve(), PERF/'test_inference_31b_isolated_budget.py',
        PERF/'test_inference_adk_31b_natural_pipeline.py', PERF/'gpu_queue.py', ROOT/'benchmarks/gpu_setup/run.py'))
    job = dict(label='adk-31b-natural-pipeline-20261018-v1', kind='performance', gpus=list(range(6)), cpu_threads=22,
        worker_threads=1, max_ram_gib=195, timeout_seconds=1300,
        command=[str(ROOT/'benchmarks/.venv/bin/python'), str(PERF/'inference_adk_admitted_campaign.py'), '--spec', str(path), '--output', '{output}'],
        source_sha256={str(p):sha(p) for p in sorted(sources)}, decision=spec['contract'])
    validate(job); manifest = HERE/'natural_pipeline_job_v1.json'; save(manifest, job)
    decision = HERE/'natural_pipeline_admission_decision_v1.json'
    save(decision, dict(prepared=True, CPU_passed=True, final_acceptance='Native agent/SWE workload including long replies',
        diagnostic_only=True, prior_prefill51pct_satisfies_final_goal=False, hard_bound_seconds=1300,
        why_cheaper_evidence_insufficient=spec['contract'], spec_sha256=sha(path), job_sha256=sha(manifest)))
    if admit:
        state = json.loads(subprocess.check_output([sys.executable, str(PERF/'gpu_queue.py'), 'status'], text=True))
        age = (datetime.now(timezone.utc)-datetime.fromisoformat(state['utc'])).total_seconds()
        assert -2 <= age <= 30 and not state['paused'] and not state['sensing_error'] and not state['orphaned_jobs']
        assert 'gpu_queue.py' in Path(f'/proc/{state["daemon_pid"]}/cmdline').read_bytes().decode()
        assert shutil.disk_usage(prepared).free > 50*2**30
        assert 'rw' in subprocess.check_output(['findmnt', '-no', 'OPTIONS', '/alex'], text=True).strip().split(',')
        assert job['label'] not in state['running']+state['pending']
        subprocess.run([sys.executable, str(PERF/'gpu_queue.py'), 'enqueue', str(manifest)], check=True)
    print(json.dumps(dict(prepared=True, admitted=admit, label=job['label'], source_pins=len(sources))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--admit', action='store_true')
    prepare(parser.parse_args().admit)
