"""Prepare a bounded model canary; admission requires both native GPU probes."""
import argparse
import ast
import json
from pathlib import Path
import shutil
import subprocess
import sys

from prepare_partition import ROOT, HERE, PERF, sha, save
from gpu_queue import validate
import inference_adk_31b_singleton_fit as controller


def prepare(admit):
    spec = json.loads((HERE/'singleton_fit_spec_v2.json').read_text()); previous_bundle = Path(spec['bundle'])
    prepared = Path('/alex/gemma_swe_artifacts/31b_mfu50_20261018/cast_prefix_prepared_v1'); bundle = prepared/'bundle'
    bundle.mkdir(parents=True, exist_ok=True)
    for name in ('inference_31b_singleton_witness.py', 'inference_31b_cast_witness.py', 'inference_adk_qat_attention_probe.py'):
        source = PERF/name; target = bundle/name
        if target.exists():
            assert sha(target) == sha(source)
        else:
            shutil.copyfile(source, target)
    spec.update(bundle=str(bundle), work='/alex/gemma_swe_artifacts/31b_mfu50_20261018/cast_prefix_v1',
                container='gemma31b-cast-prefix-v1', port=20394, emulate_precision_casts=True)
    spec['server_command'][-1] = 'inference_31b_cast_witness.CastWitness'
    spec['source_sha256'] = {p: digest for p, digest in spec['source_sha256'].items() if not Path(p).is_relative_to(previous_bundle)}
    spec['source_sha256'].update({str(p): sha(p) for p in bundle.glob('*.py')})
    spec['contract'] = ('One bounded singleton31B/5090 cold model test of the native global TORCHINDUCTOR_EMULATE_PRECISION_CASTS=1 policy, '
        'only after both5090/4090 operation screens pass prospective FP64/FP32/BF16 gates. Changes no weights/QAT/BF16 activation+KV/natural stopping/seed/parser/context. '
        'TP1PP1DP1/one sequence/2048prefill/.9memory/32K, nativeV2async/two slots/APCoff. The prior default-policy singleton fits32K but fails original-correct GSM340. '
        'Actual loaded worker metadata including cast policy before/after; retain compiler sources for codegen verification. '
        'Same original seven sensitive prompts85/408/340/828-831 twice, natural512/greedy42, original public numeric grader. Stop first original-correct loss or repeat change. '
        'Only after all14 pass, original31489-token retrieval12/natural128. No labels/reference continuations enter model prompts. '
        'Expected150-400s,900s bound/660s startup;15calls/7296maxgeneration;6CPU48GiBhost/Docker4CPU32GiB. One exact GPU5 UUID; GPU6excluded. '
        'Same-interval one-board power/energy/PCIe sampled; no DRAM or isolated six-GPU speed/MFU/full1501/no-loss/600s claim. '
        'Operation evidence cannot establish branch-level argmax or answer preservation, so this bounded test is needed before full evaluation. No automatic successor.')
    cpu_path = HERE/'cast_prefix_installed_CPU_v1.json'
    if not cpu_path.exists():
        code = '''import json,sys
import vllm.platforms as platforms
from vllm.platforms.cpu import CpuPlatform
platforms._current_platform=CpuPlatform()
from vllm.entrypoints.launchers.cli_args import make_arg_parser
from vllm.utils.argparse_utils import FlexibleArgumentParser
from torch._inductor import config
from inference_31b_cast_witness import CastWitness
args=make_arg_parser(FlexibleArgumentParser()).parse_args(json.loads(sys.argv[1]))
assert config.emulate_precision_casts is True
assert args.worker_extension_cls=='inference_31b_cast_witness.CastWitness'
assert (args.tensor_parallel_size,args.pipeline_parallel_size,args.max_num_seqs,args.max_num_batched_tokens,args.max_model_len)==(1,1,1,2048,32768)
assert args.dtype=='bfloat16' and args.kv_cache_dtype=='auto' and args.gpu_memory_utilization==.9 and args.seed==42
assert args.enable_prefix_caching is False and args.profiler_config.profiler is None and args.scheduler_cls is None
assert callable(CastWitness.gemma31b_singleton_witness)
print(json.dumps(dict(passed=True,CPU_only=True,model_startups=0,GPU_devices=0,parsed_native_CLI=True,emulate_precision_casts=config.emulate_precision_casts,observer_imported=True)))
'''
        command = ['docker', 'run', '--rm', '--read-only', '--tmpfs', '/tmp:rw,size=128m', '--network', 'none', '--cpus', '1', '--memory', '2g',
                   '--mount', 'type=bind,src='+str(bundle)+',dst=/observer,readonly', '-e', 'PYTHONPATH=/observer', '-e', 'PYTHONDONTWRITEBYTECODE=1',
                   '-e', 'NVIDIA_VISIBLE_DEVICES=void', '-e', 'CUDA_VISIBLE_DEVICES=', '-e', 'OMP_NUM_THREADS=1', '-e', 'TORCHINDUCTOR_EMULATE_PRECISION_CASTS=1',
                   '--entrypoint', '/usr/bin/python3', spec['image'], '-c', code, json.dumps(spec['server_command'][3:])]
        result = subprocess.run(command, capture_output=True, text=True, timeout=60)
        save(cpu_path, dict(command=command, returncode=result.returncode, stdout=result.stdout, stderr=result.stderr))
    assert json.loads(cpu_path.read_text())['returncode'] == 0
    launch = controller.docker_command(spec, Path(spec['work']))
    assert launch.count('TORCHINDUCTOR_EMULATE_PRECISION_CASTS=1') == 1
    assert launch[launch.index('--gpus')+1] == 'device='+spec['gpu_uuid']
    path = HERE/'cast_prefix_spec_v1.json'; save(path, spec)
    sources = set(); pending = [PERF/'inference_adk_31b_singleton_fit.py', PERF/'inference_31b_cast_witness.py']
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
    sources.update((path, cpu_path, Path(__file__).resolve(), PERF/'test_inference_adk_31b_cast_prefix.py', PERF/'test_inference_adk_31b_singleton_fit.py', HERE/'cast_screen_numeric_contract_v1.json'))
    if admit:
        gate_path = HERE/'cast_screen_closed_audit_v3.json'; gate = json.loads(gate_path.read_text())
        assert gate['closed'] and gate['numerical_screen_passed'] and set(gate['diagnostics']) == {'sm120', 'sm89'}
        sources.add(gate_path)
    job = dict(label='adk-31b-cast-prefix-single5090-20261018-v1', kind='diagnostic', gpus=[5], cpu_threads=6, worker_threads=1, max_ram_gib=48, timeout_seconds=900,
               command=[str(ROOT/'benchmarks/.venv/bin/python'), str(PERF/'inference_adk_31b_singleton_fit.py'), '--spec', str(path), '--output', '{output}'],
               source_sha256={str(p): sha(p) for p in sorted(sources)}, decision=spec['contract'])
    validate(job)
    if admit:
        state = json.loads(subprocess.check_output([sys.executable, str(PERF/'gpu_queue.py'), 'status'], text=True))
        assert not state['paused'] and not state['sensing_error'] and not state['orphaned_jobs']
        manifest = HERE/'cast_prefix_admitted_job_v1.json'; save(manifest, job)
        subprocess.run([sys.executable, str(PERF/'gpu_queue.py'), 'enqueue', str(manifest)], check=True)
    else:
        save(HERE/'cast_prefix_conditional_job_v2.json', job)
    print(json.dumps(dict(prepared=True, admitted=admit, operation_gate_required=True)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--admit', action='store_true')
    prepare(parser.parse_args().admit)
