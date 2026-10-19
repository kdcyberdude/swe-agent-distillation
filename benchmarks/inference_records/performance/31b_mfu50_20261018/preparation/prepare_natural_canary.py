"""Admit only the26-response natural canary after the independently passed screen."""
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

ROOT=Path(__file__).resolve().parents[5];PERF=ROOT/'benchmarks/training_perf';HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(PERF))
import inference_adk_31b_request_pipeline_canary as canary
from gpu_queue import validate


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def save(path,value):
    text=json.dumps(value,indent=2)+'\n'
    if path.exists():
        if path.read_text()!=text:raise ValueError('Preserve differing retained preparation')
    else:path.write_text(text)


def prepare(admit):
    spec=json.loads((HERE/'request_pipeline_spec_v2.json').read_text())
    old=json.loads((PERF/'research/inference_adk_31b_concurrency2_canary_20261017_v2.json').read_text())
    prepared=Path('/alex/gemma_swe_artifacts/31b_mfu50_20261018/request_pipeline_natural_canary_v1');prepared.mkdir(parents=True,exist_ok=True)
    for name,digest in spec['prepared_sources_sha256'].items():
        source=Path(spec['prepared'])/name;assert sha(source)==digest
        target=prepared/name;target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():assert sha(target)==digest
        else:shutil.copyfile(source,target)
    audit=HERE/'request_pipeline_closed_audit_v2.json'
    spec.update(prepared=str(prepared),short_screen=str(audit),short_screen_sha256=sha(audit),
        b1_reference=old['b1_reference'],campaign_driver=str(PERF/'inference_adk_31b_request_pipeline_canary.py'),
        campaign_driver_sha256=sha(PERF/'inference_adk_31b_request_pipeline_canary.py'))
    spec['overrides']['port']=20349
    spec['contract']=('Next cheap natural-stopping gate after independently audited54-response fixed-work1.647x gain. '
        'Same qualified originalQAT/BF16/KVauto/TP1PP6/DP1/canonical0-5/engine42/.8/APCoff/maxseq6/chunk2048/'
        'V2/sevenQueueSlots/32K, same guarded single-request scheduler and cold private caches. '
        'Original GSM828-833 and HumanEval126-131 companion groups as six independent HTTP requests, '
        'plus native-newlycorrect GSM340 solo; repeat twice for at most26 natural responses. '
        'Preserve original prompts/greedy42/caps512and1024/stop; never expose answers or tests toHTTP. '
        'Compare with unchanged1458-correct B1 reference using original public grader. '
        'Stop after first failed or unstable batch; retain every response and native witness, rawpreempt0/cache0. '
        'Actual single-request model batches must be witnessed despite six concurrent HTTP calls. '
        'Short canary only: no full1501 retry, real600s performance run or automaticGPU successor admitted. '
        'SixGPU exclusive queue after existingwork/GPU6 excluded/22CPU195GiB/Docker16CPU64GiB/900s including startup. '
        'No model/precision/quantization/kernel changes and no50% claim.')
    specpath=HERE/'request_pipeline_natural_canary_spec_v1.json';save(specpath,spec)
    canary.contract(spec)
    sys.path.insert(0,str(prepared));loader=importlib.util.spec_from_file_location('natural_canary_CPU',prepared/'benchmark.py')
    benchmark=importlib.util.module_from_spec(loader);loader.loader.exec_module(benchmark);seen={}
    class Boundary(Exception):pass
    def boundary(args,settings,configure):
        configure(benchmark);benchmark.IMAGE=settings['image']
        config=benchmark.normalize(json.loads((prepared/'run-config.json').read_text())|settings['overrides'],prepared)
        directory=prepared/'CPU_PRIVATE';directory.mkdir(exist_ok=True)
        command=benchmark.docker_command(config,prepared,directory,'CPU_NO_ENGINE')
        assert config['vllm_extra_args'][:-2]==spec['overrides']['vllm_extra_args']
        assert config['vllm_extra_args'][-1]=='inference_31b_request_pipeline.RequestPipelineScheduler'
        assert 'CUDA_VISIBLE_DEVICES='+','.join(spec['serving_gpu_uuids']) in command
        assert json.loads((directory/'request_pipeline_mode.json').read_text())==dict(phase='startup',isolated=True)
        assert '--profiler-config' not in config['vllm_extra_args']
        seen.update(actual_frozen_normalizer_Docker=True,initial_isolated_mode=True,profiler_disabled=True)
        raise Boundary
    original=canary.pipeline.native.run;canary.pipeline.native.run=boundary
    try:
        try:canary.run(SimpleNamespace(output=prepared/'CPU_NOT_CREATED'),spec)
        except Boundary:pass
        else:raise ValueError('CPU launch boundary not reached')
    finally:canary.pipeline.native.run=original
    assert subprocess.check_output(['docker','image','inspect','-f','{{.Id}}',spec['image']],text=True).strip()==spec['image_id']
    reference=[json.loads(line) for line in Path(spec['b1_reference']['outputs']).read_text().splitlines()]
    selected={(kind,i) for kind,indices in canary.CANARIES for i in indices}
    tokens=2*sum(len(row['token_ids']) for row in reference if (row['dataset'],row['index']) in selected)
    proof=HERE/'request_pipeline_natural_canary_CPU_v1.json'
    save(proof,dict(passed=True,CPU_regressions=7,model_startups=0,HTTP_requests=0,spec_sha256=sha(specpath),
        reference_natural_generated_tokens_for26responses=tokens,
        reused_installed_scheduler_CPU_proof=str(HERE/'request_pipeline_installed_CPU_v2.json'),**seen))
    sources=set();pending=[PERF/'inference_adk_31b_request_pipeline_canary.py',PERF/'inference_adk_admitted_campaign.py']
    while pending:
        path=pending.pop()
        if path in sources:continue
        sources.add(path)
        for node in ast.walk(ast.parse(path.read_text())):
            names=[a.name for a in node.names] if isinstance(node,ast.Import) else [node.module] if isinstance(node,ast.ImportFrom) and node.module else []
            for name in names:
                dependency=PERF/(name.split('.')[0]+'.py')
                if dependency.exists():pending.append(dependency)
    sources.update([PERF/'inference_31b_request_pipeline.py',PERF/'test_inference_adk_31b_request_pipeline_canary.py',
        ROOT/'benchmarks/gpu_setup/run.py',specpath,proof,Path(__file__).resolve(),audit])
    job=dict(label='adk-31b-request-isolated-natural-canary-20261018-v1',kind='performance',gpus=list(range(6)),
        cpu_threads=22,worker_threads=1,max_ram_gib=195,timeout_seconds=900,
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(PERF/'inference_adk_admitted_campaign.py'),'--spec',str(specpath),'--output','{output}'],
        source_sha256={str(p):sha(p) for p in sorted(sources)},decision=spec['contract'])
    validate(job);manifest=HERE/'request_pipeline_natural_canary_job_v1.json';save(manifest,job)
    if admit:
        state=json.loads(subprocess.check_output([sys.executable,str(PERF/'gpu_queue.py'),'status'],text=True))
        assert not state['paused'] and not state['sensing_error']
        subprocess.run([sys.executable,str(PERF/'gpu_queue.py'),'enqueue',str(manifest)],check=True)
    print(json.dumps(dict(prepared=True,admitted=admit,maximum_responses=26,reference_generated_tokens=tokens,source_pins=len(sources))))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--admit',action='store_true')
    prepare(parser.parse_args().admit)
