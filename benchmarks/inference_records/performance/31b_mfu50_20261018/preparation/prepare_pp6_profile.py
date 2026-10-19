"""Prepare and optionally enqueue a bounded profile, leaving live jobs intact."""
import argparse
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[5]
PERF = ROOT / 'benchmarks/training_perf'
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(PERF))
import inference_adk_31b_pp6_profile as profile
from gpu_queue import validate


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    text = json.dumps(value, indent=2) + '\n'
    if path.exists():
        if path.read_text() != text:
            raise ValueError('Preserve differing retained preparation: ' + str(path))
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)


def prepare(admit):
    baseline = PERF / 'research/inference_adk_31b_qualified_native10m_20261017_v1.json'
    spec = json.loads(baseline.read_text())
    prepared = Path('/alex/gemma_swe_artifacts/31b_mfu50_20261018/qualified_pp6_profile_v1')
    prepared.mkdir(parents=True, exist_ok=True)
    for name, digest in spec['prepared_sources_sha256'].items():
        source = Path(spec['prepared']) / name
        if sha(source) != digest:
            raise ValueError('Frozen prepared source changed')
        target = prepared / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            if sha(target) != digest:
                raise ValueError('Preserve differing prepared source')
        else:
            shutil.copyfile(source, target)
    old = ROOT / 'benchmarks/inference_records/performance/adk_inference_20m_20261016'
    audit = old / 'preparation/31b_b1_closed_prefix_audit_v1.json'
    prefix = json.loads(audit.read_text())
    history = next(Path(p) for p in prefix['source_sha256'] if p.endswith('/history_screen/responses.jsonl'))
    spec.pop('compile_cache', None)
    spec.update(prepared=str(prepared), campaign_driver=str(PERF / 'inference_adk_31b_pp6_profile.py'),
        campaign_driver_sha256=sha(PERF / 'inference_adk_31b_pp6_profile.py'),
        data='/alex/gemma_swe_artifacts/mirage_inference_20261015/tool_replay_large_v1.json',
        data_sha256='5a6eaa6b1140a4dd2d470b5c5d6ee25aec679f777a7ba051d5a74c98393c3e49',
        history_reference=str(history), history_reference_sha256=sha(history), history_audit=str(audit),
        retainer=str(old / 'preparation/retain_inference_evidence.py'),
        retained_run=str(HERE.parent / 'qualified_pp6_profile_v2/run'),
        compiler_cache_policy='Cold private compiler cache: all2173 old seed files are absent; original manifest retained.')
    spec['overrides']['port'] = 20347
    spec['contract'] = ('Bounded current-quality-policy profile: native TP1/PP6 B1, unchanged QAT weights, '
        'BF16 activations/KV, seed42, .8 memory, maxseq6, chunk2048, APCoff, 32K. '
        'Do not reuse TP2/PP3 kernel attribution as PP6 evidence. Seven fixed128/top5 requests, '
        'two real histories before/profile/after plus warmup. At most25 traced model steps per request; '
        'CPU stacks/shapes/memory disabled. Compare every phase against the independently audited B1 '
        'history bytes with exact token/text/finish/top5/5e-4/cache0/preempt0 gates. '
        'Record six-rank Torch traces, DRAM/PCIe and board energy over the diagnostic. '
        'No full-quality rerun, no automatic optimization admission, and no sustained50% claim. '
        'Cold private compile because all2173 old seed files are absent. '
        'All physical0-5 exclusive; GPU6 excluded;22CPU/195GiB, Docker16CPU/64GiB,900s total bound. '
        'Existing running/queued jobs retain priority; release resources at completion.')
    specpath = HERE / 'qualified_pp6_profile_spec_v2.json'
    save(specpath, spec)
    cache = profile.contract(spec)
    module = importlib.util.spec_from_file_location('qualified_pp6_profile_CPU', prepared / 'benchmark.py')
    benchmark = importlib.util.module_from_spec(module)
    sys.path.insert(0, str(prepared))
    module.loader.exec_module(benchmark)
    original_run = profile.native.run
    observed = {}

    class Boundary(Exception):
        pass

    def boundary(args, settings, configure):
        configure(benchmark)
        config = benchmark.normalize(json.loads((prepared / 'run-config.json').read_text()) | settings['overrides'], prepared)
        benchmark.IMAGE = settings['image']
        # Intercept copies only: qualified.contract already hashed every seed file.
        original_copy = profile.qualified.shutil.copyfile
        copies = []
        try:
            profile.qualified.shutil.copyfile = lambda a,b: copies.append((a,b))
            command = benchmark.docker_command(config, prepared, prepared / 'CPU_PRIVATE', 'CPU_NO_ENGINE')
        finally:
            profile.qualified.shutil.copyfile = original_copy
        if len(copies) != (len(cache['files']) if cache else 0) or 'CUDA_VISIBLE_DEVICES='+','.join(spec['serving_gpu_uuids']) not in command:
            raise ValueError('Compiler cache or physical GPU mapping changed')
        if json.loads(config['vllm_extra_args'][-1]) != profile.PROFILER:
            raise ValueError('Unbounded profiler configuration')
        if config['vllm_extra_args'][:-2] != spec['overrides']['vllm_extra_args']:
            raise ValueError('Serving flags changed beyond profiler observation')
        observed.update(actual_frozen_normalizer_and_Docker=True, verified_cache_files=len(copies),
            profiler=profile.PROFILER, native_vllm_python=config['native_vllm_python'])
        raise Boundary

    profile.native.run = boundary
    try:
        try:
            profile.run(SimpleNamespace(output=prepared / 'CPU_NOT_CREATED'), spec)
        except Boundary:
            pass
        else:
            raise ValueError('Expected CPU launch boundary')
    finally:
        profile.native.run = original_run
    if subprocess.check_output(['docker','image','inspect','-f','{{.Id}}',spec['image']], text=True).strip() != spec['image_id']:
        raise ValueError('Serving image changed')
    program = ('import json,importlib.metadata;from vllm.config.profiler import ProfilerConfig;'
        'p=ProfilerConfig(**json.loads('+repr(json.dumps(profile.PROFILER))+'));'
        'assert p.max_iterations==25 and p.ignore_frontend;'
        'print(json.dumps(dict(version=importlib.metadata.version("vllm"),max_iterations=p.max_iterations)))')
    result = subprocess.run(['docker','run','--rm','--network','none','--cpus','2','--memory','4g',
        '-e','CUDA_VISIBLE_DEVICES=','-e','NVIDIA_VISIBLE_DEVICES=void','--entrypoint','/usr/bin/python3',
        spec['image_id'],'-c',program], text=True, capture_output=True, timeout=60)
    save(HERE / 'installed_profiler_CPU_v1.json', dict(returncode=result.returncode, stdout=result.stdout, stderr=result.stderr))
    if result.returncode:
        raise ValueError('Installed CPU profiler configuration rejected; preserve failure')
    proof = HERE / 'qualified_pp6_profile_CPU_v2.json'
    save(proof, dict(passed=True, model_startups=0, HTTP_requests_sent=0,
        spec_sha256=sha(specpath), driver_sha256=spec['campaign_driver_sha256'], **observed))
    pending = [PERF / 'inference_adk_31b_pp6_profile.py', PERF / 'inference_adk_admitted_campaign.py']
    sources = set()
    while pending:
        path = pending.pop()
        if path in sources:
            continue
        sources.add(path)
        for node in ast.walk(ast.parse(path.read_text())):
            names = ([a.name for a in node.names] if isinstance(node, ast.Import) else
                [node.module] if isinstance(node, ast.ImportFrom) and node.module else [])
            for name in names:
                dependency = PERF / (name.split('.')[0] + '.py')
                if dependency.exists():
                    pending.append(dependency)
    sources.update([specpath, proof, Path(spec['retainer']), Path(__file__).resolve(),
        PERF / 'test_inference_adk_31b_pp6_profile.py', ROOT / 'benchmarks/gpu_setup/run.py'])
    job = dict(label='adk-31b-qualified-pp6-profile-20261018-v2', kind='performance', gpus=list(range(6)),
        cpu_threads=22, worker_threads=1, max_ram_gib=195, timeout_seconds=900,
        command=[str(ROOT / 'benchmarks/.venv/bin/python'), str(PERF / 'inference_adk_admitted_campaign.py'),
            '--spec', str(specpath), '--output', '{output}'],
        source_sha256={str(p):sha(p) for p in sorted(sources)}, decision=spec['contract'])
    validate(job)
    manifest = HERE / 'qualified_pp6_profile_job_v2.json'
    save(manifest, job)
    if admit:
        state = json.loads(subprocess.check_output([sys.executable, str(PERF / 'gpu_queue.py'), 'status'], text=True))
        if state['sensing_error'] or state['paused']:
            raise ValueError('GPU queue is not ready; do not override pause or ownership')
        subprocess.run([sys.executable, str(PERF / 'gpu_queue.py'), 'enqueue', str(manifest)], check=True)
    print(json.dumps(dict(prepared=True, admitted=admit, label=job['label'], source_pins=len(sources))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--admit', action='store_true')
    prepare(parser.parse_args().admit)
