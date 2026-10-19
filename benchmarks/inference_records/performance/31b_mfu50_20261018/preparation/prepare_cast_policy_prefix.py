"""Transfer a numerically screened, singleton-passing policy to native PP6."""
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
import inference_adk_31b_cast_policy_prefix as controller


def prepare(admit):
    proof = HERE/'cast_prefix_closed_audit_v1.json'; assert json.loads(proof.read_text())['cast_prefix_screen_passed']
    numeric = HERE/'cast_screen_closed_audit_v3.json'; assert json.loads(numeric.read_text())['numerical_screen_passed']
    spec = json.loads((HERE/'policy_prefix_cold0_spec_v1.json').read_text()); driver = PERF/'inference_adk_31b_cast_policy_prefix.py'
    prepared = Path('/alex/gemma_swe_artifacts/31b_mfu50_20261018/cast_policy_prefix_v1'); prepared.mkdir(exist_ok=True)
    for relative, digest in spec['prepared_sources_sha256'].items():
        source = Path(spec['prepared'])/relative; assert sha(source) == digest; copy(source, prepared/relative)
    bundle = prepared/'scheduler_bundle'; bundle.mkdir(exist_ok=True)
    for key in ('scheduler_module', 'partition_witness_module', 'budget_scheduler_module'):
        source = Path(spec[key]); target = bundle/source.name; copy(source, target); spec[key] = str(target)
    for name in ('inference_31b_policy_witness.py', 'inference_31b_cast_policy_witness.py', 'inference_adk_qat_attention_probe.py'):
        copy(PERF/name, bundle/name)
    witness = bundle/'inference_31b_cast_policy_witness.py'
    spec.update(prepared=str(prepared), campaign_driver=str(driver), campaign_driver_sha256=sha(driver),
                policy_witness_module=str(witness), policy_witness_module_sha256=sha(witness))
    spec['overrides']['port'] = 20396
    spec['contract'] = ('One cold native PP6 cast-preservation original-prefix screen after120 numerical cases on5090/4090 and all15 singleton replies pass. '
        'Heterogeneous partition12,12,8,9,7,12 on exactGPUs0-5; GPU6excluded. OriginalQAT/BF16activation+KV/TP1PP6DP1/.8/maxseq6/32K/2048capacity/APCoff/V2/sevenfeedbackslots. '
        'Native TORCHINDUCTOR_EMULATE_PRECISION_CASTS=1; native deterministic/batch-invariant and separateVLLMbatchinvariant flags0. Read actualflags/dtypes/all60layerplacement before/after; retain generatedcompiler sources. '
        'Original seven GSM85/408/340/828-831 prompts under1K/2K/1K native caps:21 serial globalB1 replies, natural512/greedy42, no warmup before first prefix. '
        'All21 causal observations retained even if wrong, independent publichost regrade and same-engine repeats, rawcache0/preempt0 and actual nonbinding prefixgeometry. '
        'Singleton correctness cannot establish PP-boundary/heterogeneous correctness; cheaper CPU launch checks cannot do this. '
        'Expected240-400s/900s hardbound/21x512=10752maxgeneratedtokens;22CPU195GiBhost/Docker16CPU64GiB/exclusiveall0-5. '
        'Currentboot counter admission, actual post-end six-board power/energy/DRAM/PCIe coverage. No MFU/full1501/all1458-correct/600s qualification or automatic successor. '
        'Privatecoldcaches, no cache seeding/modelprompt/referencecontinuation/label changes. All earlier failed gates remain failed.')
    cache = controller.base.contract(spec); sys.path.insert(0, str(prepared))
    loader = importlib.util.spec_from_file_location('cast_policy_CPU', prepared/'benchmark.py'); benchmark = importlib.util.module_from_spec(loader); loader.loader.exec_module(benchmark)
    controller.base.configure(benchmark, spec, cache, policy=controller.POLICY, extension=controller.EXTENSION)
    benchmark.IMAGE = spec['image']; config = benchmark.normalize(json.loads((prepared/'run-config.json').read_text()) | spec['overrides'], prepared)
    directory = prepared/'CPU_PRIVATE'; directory.mkdir(exist_ok=True); command = benchmark.docker_command(config, prepared, directory, 'CPU_NO_ENGINE')
    assert config['vllm_extra_args'] == spec['overrides']['vllm_extra_args']+['--scheduler-cls', 'inference_31b_prefill_budget.BudgetScheduler', '--worker-extension-cls', controller.EXTENSION]
    assert (config['context_length'], config['tensor_parallel'], config['pipeline_parallel'], config['data_parallel']) == (32768, 1, 6, 1)
    assert 'CUDA_VISIBLE_DEVICES='+','.join(spec['serving_gpu_uuids']) in command and 'VLLM_PP_LAYER_PARTITION=12,12,8,9,7,12' in command
    for key, value in controller.POLICY.items():
        assert command.count(key+'='+value) == 1
    cpu = HERE/'cast_policy_prefix_CPU_v1.json'
    if not cpu.exists():
        code = '''import json,torch
from torch._inductor import config
from inference_31b_cast_policy_witness import CastPolicyWitness
assert config.emulate_precision_casts and not config.deterministic and not config.batch_invariant
assert not torch.are_deterministic_algorithms_enabled() and callable(CastPolicyWitness.gemma31b_partition_witness)
print(json.dumps(dict(passed=True,CPU_only=True,GPU_devices=0,model_startups=0,observer_imported=True,emulate_precision_casts=config.emulate_precision_casts)))
'''
        argv = ['docker', 'run', '--rm', '--read-only', '--tmpfs', '/tmp:rw,size=128m', '--network', 'none', '--cpus', '1', '--memory', '1g',
                '--mount', 'type=bind,src='+str(bundle)+',dst=/observer,readonly', '-e', 'PYTHONPATH=/observer', '-e', 'PYTHONDONTWRITEBYTECODE=1',
                '-e', 'NVIDIA_VISIBLE_DEVICES=void', '-e', 'CUDA_VISIBLE_DEVICES=', '-e', 'OMP_NUM_THREADS=1']
        for key, value in controller.POLICY.items():
            argv += ['-e', key+'='+value]
        argv += ['--entrypoint', '/usr/bin/python3', spec['image'], '-c', code]
        result = subprocess.run(argv, capture_output=True, text=True, timeout=45)
        save(cpu, dict(returncode=result.returncode, stdout=result.stdout, stderr=result.stderr, command=command, actual_frozen_launch_checked=True, CPU_regressions=6))
    assert json.loads(cpu.read_text())['returncode'] == 0
    path = HERE/'cast_policy_prefix_spec_v1.json'; save(path, spec)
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
    sources.update((proof, numeric, path, cpu, Path(__file__).resolve(), HERE/'prepare_partition.py', HERE/'prepare_policy_prefix.py',
                    PERF/'test_inference_adk_31b_cast_policy_prefix.py', PERF/'test_inference_adk_31b_policy_prefix.py', PERF/'gpu_queue.py', ROOT/'benchmarks/gpu_setup/run.py'))
    job = dict(label='adk-31b-cast-policy-prefix-20261018-v1', kind='performance', gpus=list(range(6)), cpu_threads=22, worker_threads=1, max_ram_gib=195, timeout_seconds=900,
               command=[str(ROOT/'benchmarks/.venv/bin/python'), str(PERF/'inference_adk_admitted_campaign.py'), '--spec', str(path), '--output', '{output}'],
               source_sha256={str(p): sha(p) for p in sorted(sources)}, decision=spec['contract'])
    validate(job); manifest = HERE/'cast_policy_prefix_job_v1.json'; save(manifest, job)
    if admit:
        state = json.loads(subprocess.check_output([sys.executable, str(PERF/'gpu_queue.py'), 'status'], text=True))
        assert not state['paused'] and not state['sensing_error'] and not state['orphaned_jobs']
        subprocess.run([sys.executable, str(PERF/'gpu_queue.py'), 'enqueue', str(manifest)], check=True)
    print(json.dumps(dict(prepared=True, admitted=admit, GPU_jobs=1, replies=21)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--admit', action='store_true')
    prepare(parser.parse_args().admit)
