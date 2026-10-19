"""Freeze matched useful32K performance and natural-cap math/code screening."""
import argparse
import ast
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

from prepare_partition import ROOT, HERE, PERF, sha, save
from prepare_policy_prefix import copy
from gpu_queue import validate
import inference_adk_31b_cast_budget as controller


def prepare(admit):
    proofs = [HERE/name for name in ('cast_screen_closed_audit_v3.json', 'cast_prefix_closed_audit_v1.json', 'cast_policy_prefix_closed_audit_v1.json')]
    for path, key in zip(proofs, ('numerical_screen_passed', 'cast_prefix_screen_passed', 'cast_policy_prefix_screen_passed'), strict=True):
        assert json.loads(path.read_text())[key]
    spec = json.loads((HERE/'cast_policy_prefix_spec_v1.json').read_text()); driver = PERF/'inference_adk_31b_cast_budget.py'
    prepared = Path('/alex/gemma_swe_artifacts/31b_mfu50_20261018/cast_budget_v1'); prepared.mkdir(exist_ok=True)
    for relative, digest in spec['prepared_sources_sha256'].items():
        source = Path(spec['prepared'])/relative; assert sha(source) == digest; copy(source, prepared/relative)
    bundle = prepared/'scheduler_bundle'; bundle.mkdir(exist_ok=True)
    for key in ('scheduler_module', 'partition_witness_module', 'budget_scheduler_module', 'policy_witness_module'):
        source = Path(spec[key]); target = bundle/source.name; copy(source, target); spec[key] = str(target)
    for name in ('inference_31b_policy_witness.py', 'inference_adk_qat_attention_probe.py'):
        copy(PERF/name, bundle/name)
    spec.update(prepared=str(prepared), campaign_driver=str(driver), campaign_driver_sha256=sha(driver)); spec['overrides']['port'] = 20398
    spec['contract'] = ('One cold cast-preserving heterogeneousPP6 engine for original useful near32K2K/1K/2K performance plus30 natural-cap math/code replies. '
        'Admission requires120 operation cases,15 singleton and21 PP6 original replies independently pass; all earlier failed default-policy/energy gates remain failed. '
        'Original partition12,12,8,9,7,12/exactUUIDs0-5/TP1PP6DP1/.8/maxseq6/2048capacity/32K/APCoff/V2/seven slots/QAT/BF16activation+KV/greedy42. '
        'Native global precision-cast preservation1, other compiler andVLLMbatchinvariant flags0, actual flags/all60layers before/after and retained compiler sources. '
        'Each performance phase has one excluded warmup then six original31489-token retrieval12-17 requests, natural128cap; same-engine token/text/finish/top5/logprob5e-4 and public quality unchanged. '
        'Measured-only server prefill/decode histograms and fullwall usefulMFU use original1124.1TF denominator; actual1K/2K batches/cache0/preempt0 required. '
        'Then original15correct math/code cases twice (GSM85/408/340/828-833,HumanEval126-131), serial natural512/1024 caps, stop first original-correct loss or repeat change. '
        'Public graders and labels remain host-side; no reference continuation in prompts. Post-quality wait for actual all-six board tail also brackets final performance control. '
        'Expected450-700s cold+work/grading,1200s queue hardbound/51maxresponses/24192maxgeneratedtokens;22CPU195GiBhost/Docker16CPU64GiB/exclusive0-5/GPU6excluded. '
        'Native660s hardware collectors begin after startup; any missing measured-window coverage fails, never extrapolate. '
        'Cheaper small-prefix checks do not establish this changed arithmetic speed, useful32K behavior or code quality. No full1501/1458-correct or600s qualification and no automatic successor.')
    cache = controller.canary.contract(spec); sys.path.insert(0, str(prepared))
    loader = importlib.util.spec_from_file_location('cast_budget_CPU', prepared/'benchmark.py'); benchmark = importlib.util.module_from_spec(loader); loader.loader.exec_module(benchmark)
    controller.policy.base.configure(benchmark, spec, cache, policy=controller.policy.POLICY, extension=controller.policy.EXTENSION)
    benchmark.IMAGE = spec['image']; config = benchmark.normalize(json.loads((prepared/'run-config.json').read_text()) | spec['overrides'], prepared)
    directory = prepared/'CPU_PRIVATE'; directory.mkdir(exist_ok=True); command = benchmark.docker_command(config, prepared, directory, 'CPU_NO_ENGINE')
    assert config['vllm_extra_args'] == spec['overrides']['vllm_extra_args']+['--scheduler-cls', 'inference_31b_prefill_budget.BudgetScheduler', '--worker-extension-cls', controller.policy.EXTENSION]
    assert (config['context_length'], config['tensor_parallel'], config['pipeline_parallel'], config['data_parallel'], config['minutes']) == (32768, 1, 6, 1, 10)
    assert 'CUDA_VISIBLE_DEVICES='+','.join(spec['serving_gpu_uuids']) in command and 'VLLM_PP_LAYER_PARTITION=12,12,8,9,7,12' in command
    for key, value in controller.policy.POLICY.items():
        assert command.count(key+'='+value) == 1
    installed = HERE/'cast_policy_prefix_CPU_v1.json'; assert json.loads(installed.read_text())['returncode'] == 0
    cpu = HERE/'cast_budget_CPU_v1.json'
    save(cpu, dict(passed=True, controller_CPU_tests=4, original_performance_CPU_tests=4, shared_observer_closure_checked=True,
                   actual_frozen_launch_checked=True, installed_observer_CPU_sha256=sha(installed), command=command, GPU_devices=0, model_startups=0))
    path = HERE/'cast_budget_spec_v1.json'; save(path, spec)
    sources = set(); pending = [driver, PERF/'inference_adk_admitted_campaign.py', PERF/'inference_31b_cast_policy_witness.py']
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
    sources.update(proofs+[path, cpu, installed, Path(__file__).resolve(), HERE/'prepare_partition.py', HERE/'prepare_policy_prefix.py',
        PERF/'test_inference_adk_31b_cast_budget.py', PERF/'test_inference_adk_31b_prefill_budget_screen.py', PERF/'gpu_queue.py', ROOT/'benchmarks/gpu_setup/run.py'])
    job = dict(label='adk-31b-cast-budget-canary-20261018-v1', kind='performance', gpus=list(range(6)), cpu_threads=22, worker_threads=1, max_ram_gib=195, timeout_seconds=1200,
               command=[str(ROOT/'benchmarks/.venv/bin/python'), str(PERF/'inference_adk_admitted_campaign.py'), '--spec', str(path), '--output', '{output}'],
               source_sha256={str(p): sha(p) for p in sorted(sources)}, decision=spec['contract'])
    validate(job); manifest = HERE/'cast_budget_job_v1.json'; save(manifest, job)
    if admit:
        state = json.loads(subprocess.check_output([sys.executable, str(PERF/'gpu_queue.py'), 'status'], text=True))
        assert not state['paused'] and not state['sensing_error'] and not state['orphaned_jobs']
        subprocess.run([sys.executable, str(PERF/'gpu_queue.py'), 'enqueue', str(manifest)], check=True)
    print(json.dumps(dict(prepared=True, admitted=admit, max_replies=51, max_generated_tokens=24192)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--admit', action='store_true')
    prepare(parser.parse_args().admit)
