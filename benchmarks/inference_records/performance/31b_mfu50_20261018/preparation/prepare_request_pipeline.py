"""CPU-validate and optionally enqueue the request-isolated native PP6 screen."""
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
PERF = ROOT/'benchmarks/training_perf'
HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(PERF))
import inference_adk_31b_request_pipeline_screen as policy
from gpu_queue import validate


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path,value):
    text=json.dumps(value,indent=2)+'\n'
    if path.exists():
        if path.read_text()!=text:raise ValueError('Preserve differing retained preparation: '+str(path))
    else:path.write_text(text)


def prepare(admit):
    spec=json.loads((PERF/'research/inference_adk_31b_qualified_native10m_20261017_v1.json').read_text())
    prepared=Path('/alex/gemma_swe_artifacts/31b_mfu50_20261018/request_pipeline_screen_v2')
    prepared.mkdir(parents=True,exist_ok=True)
    for name,digest in spec['prepared_sources_sha256'].items():
        source=Path(spec['prepared'])/name
        if sha(source)!=digest:raise ValueError('Frozen actor/runtime source changed')
        target=prepared/name;target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():
            if sha(target)!=digest:raise ValueError('Private prepared source differs')
        else:shutil.copyfile(source,target)
    bundle=prepared/'scheduler_bundle';bundle.mkdir(exist_ok=True)
    scheduler=PERF/'inference_31b_request_pipeline.py';target=bundle/scheduler.name
    if target.exists():
        if sha(target)!=sha(scheduler):raise ValueError('Preserve differing scheduler bundle')
    else:shutil.copyfile(scheduler,target)
    spec.pop('compile_cache',None)
    spec.update(prepared=str(prepared),campaign_driver=str(PERF/'inference_adk_31b_request_pipeline_screen.py'),
        campaign_driver_sha256=sha(PERF/'inference_adk_31b_request_pipeline_screen.py'),
        scheduler_module=str(target),scheduler_module_sha256=sha(target),
        data='/alex/gemma_swe_artifacts/mirage_inference_20261015/tool_replay_large_v1.json',
        data_sha256='5a6eaa6b1140a4dd2d470b5c5d6ee25aec679f777a7ba051d5a74c98393c3e49')
    spec['overrides']['port']=20348
    spec['contract']=('Bounded same-engine native/request-isolated/native PP6 screen. Original QAT/BF16/KVauto/TP1PP6/DP1/'
        'canonical0-5/seed42/.8/APCoff/maxseq6/chunk2048/actualModelRunnerV2/sevenBatchSlots/32K remain unchanged. '
        'Pin native896-line scheduler SHA; only add one-request cap to two admission predicates, '
        'then rotate running order after a scheduled request. Native allocation/preemption/result/placeholders are retained. '
        'No projection/attention/reduction/quantization/kernel changes. Read-only source bundle; '
        'atomic selector and every-step actual request/token witness in all phases. '
        'Native serial phases bracket six concurrent independent HTTP requests in one engine, '
        'same18 original real histories/fixed128greedy42/top5/5e-4/cache0/rawpreempt0;54responses+3warmups. '
        'Frozen exact token/text/finish/top5/logprob gates and native repeatability must pass for a qualified short ratio. '
        'Earlier B2 and profiler failures remain retained. No profiler restart, no full1501 retry or automatic successor. '
        'Full1458-correct no-loss qualification and real600s/all10minute MFU>50 remain mandatory before promotion. '
        'Report short fixed-work MFU, output/wall throughput, DRAM/PCIe and board energy separately from the realADK baseline. '
        'Cold private compiler cache; all0-5 exclusive/GPU6 excluded,22CPU195GiB/Docker16CPU64GiB/900s including startup. '
        'Preserve existing queued and live work.')
    specpath=HERE/'request_pipeline_spec_v2.json';save(specpath,spec);policy.contract(spec)
    sys.path.insert(0,str(prepared))
    loader=importlib.util.spec_from_file_location('request_pipeline_CPU',prepared/'benchmark.py')
    benchmark=importlib.util.module_from_spec(loader);loader.loader.exec_module(benchmark)
    actual={}
    class Boundary(Exception):pass
    def boundary(args,settings,configure):
        configure(benchmark);benchmark.IMAGE=settings['image']
        c=benchmark.normalize(json.loads((prepared/'run-config.json').read_text())|settings['overrides'],prepared)
        private=prepared/'CPU_PRIVATE';private.mkdir(exist_ok=True)
        command=benchmark.docker_command(c,prepared,private,'CPU_NO_ENGINE')
        assert c['vllm_extra_args'][:-2]==spec['overrides']['vllm_extra_args']
        assert c['vllm_extra_args'][-2:]==['--scheduler-cls','inference_31b_request_pipeline.RequestPipelineScheduler']
        assert 'CUDA_VISIBLE_DEVICES='+','.join(spec['serving_gpu_uuids']) in command
        assert str(bundle)+':/request_pipeline:ro' in command and 'PYTHONPATH=/request_pipeline' in command
        assert json.loads((private/'request_pipeline_mode.json').read_text())==dict(phase='startup',isolated=False)
        actual.update(actual_frozen_normalizer_Docker=True,readonly_single_module_bundle=True,
            initial_selector_native=True,profiler_disabled='--profiler-config' not in c['vllm_extra_args'])
        raise Boundary
    original=policy.native.run;policy.native.run=boundary
    try:
        try:policy.run(SimpleNamespace(output=prepared/'CPU_NOT_CREATED'),spec)
        except Boundary:pass
        else:raise ValueError('CPU launch boundary was not reached')
    finally:policy.native.run=original
    if subprocess.check_output(['docker','image','inspect','-f','{{.Id}}',spec['image']],text=True).strip()!=spec['image_id']:
        raise ValueError('Serving image changed')
    program=('import json;from types import SimpleNamespace;import inference_31b_request_pipeline as p;'
        'from vllm.config import VllmConfig;'
        'c=SimpleNamespace(use_v2_model_runner=True,parallel_config=SimpleNamespace(pipeline_parallel_size=6),'
        'scheduler_config=SimpleNamespace(async_scheduling=True));'
        'assert VllmConfig.max_concurrent_batches.fget(c)==7;'
        'p.validate_runner(SimpleNamespace(use_v2_model_runner=True,max_concurrent_batches=7));'
        'print(json.dumps(dict(native_schedule_sha256=p.NATIVE_SCHEDULE_SHA256,'
        'isolated_function_compiled=callable(p.ISOLATED_SCHEDULE),model_runner="V2",pipeline_batches=7)))')
    result=subprocess.run(['docker','run','--rm','--network','none','--cpus','2','--memory','4g',
        '-e','CUDA_VISIBLE_DEVICES=','-e','NVIDIA_VISIBLE_DEVICES=void','-e','PYTHONPATH=/request_pipeline',
        '-v',str(bundle)+':/request_pipeline:ro','--entrypoint','/usr/bin/python3',spec['image_id'],'-c',program],
        capture_output=True,text=True,timeout=60)
    save(HERE/'request_pipeline_installed_CPU_v2.json',dict(returncode=result.returncode,stdout=result.stdout,stderr=result.stderr))
    if result.returncode:raise ValueError('Installed native scheduling function rejected; retain CPU failure')
    proof=HERE/'request_pipeline_CPU_v2.json'
    save(proof,dict(passed=True,model_startups=0,HTTP_requests=0,CPU_regressions=11,
        spec_sha256=sha(specpath),scheduler_sha256=sha(scheduler),**actual))
    pending=[PERF/'inference_adk_31b_request_pipeline_screen.py',PERF/'inference_adk_admitted_campaign.py'];sources=set()
    while pending:
        path=pending.pop()
        if path in sources:continue
        sources.add(path)
        for node in ast.walk(ast.parse(path.read_text())):
            names=[a.name for a in node.names] if isinstance(node,ast.Import) else [node.module] if isinstance(node,ast.ImportFrom) and node.module else []
            for name in names:
                dependency=PERF/(name.split('.')[0]+'.py')
                if dependency.exists():pending.append(dependency)
    sources.update([scheduler,specpath,proof,Path(__file__).resolve(),
        PERF/'test_inference_31b_request_pipeline.py',PERF/'test_inference_adk_31b_request_pipeline_screen.py',
        ROOT/'benchmarks/gpu_setup/run.py'])
    job=dict(label='adk-31b-request-isolated-pipeline-screen-20261018-v2',kind='performance',gpus=list(range(6)),
        cpu_threads=22,worker_threads=1,max_ram_gib=195,timeout_seconds=900,
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(PERF/'inference_adk_admitted_campaign.py'),
            '--spec',str(specpath),'--output','{output}'],source_sha256={str(p):sha(p) for p in sorted(sources)},decision=spec['contract'])
    validate(job);manifest=HERE/'request_pipeline_job_v2.json';save(manifest,job)
    if admit:
        state=json.loads(subprocess.check_output([sys.executable,str(PERF/'gpu_queue.py'),'status'],text=True))
        if state['paused'] or state['sensing_error']:raise ValueError('Queue unavailable; do not override ownership or pause')
        subprocess.run([sys.executable,str(PERF/'gpu_queue.py'),'enqueue',str(manifest)],check=True)
    print(json.dumps(dict(prepared=True,admitted=admit,label=job['label'],source_pins=len(sources))))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--admit',action='store_true')
    prepare(parser.parse_args().admit)
