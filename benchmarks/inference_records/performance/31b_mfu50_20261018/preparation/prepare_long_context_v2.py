"""Freeze one original near32K natural-stop screen; admit only when requested."""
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

ROOT=Path(__file__).resolve().parents[5];HERE=Path(__file__).resolve().parent;PERF=ROOT/'benchmarks/training_perf'
sys.path.insert(0,str(PERF))
import inference_adk_31b_long_context_screen_v2 as controller
from gpu_queue import validate


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def save(path,value):
    text=json.dumps(value,indent=2)+'\n'
    if path.exists():assert path.read_text()==text,'Preserve differing preparation'
    else:path.write_text(text)


def prepare(admit):
    spec=json.loads((HERE/'request_pipeline_natural_canary_spec_v1.json').read_text())
    prepared=Path('/alex/gemma_swe_artifacts/31b_mfu50_20261018/long_context_screen_v2');prepared.mkdir(exist_ok=True)
    for name,digest in spec['prepared_sources_sha256'].items():
        source=Path(spec['prepared'])/name;assert sha(source)==digest
        target=prepared/name;target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():assert sha(target)==digest
        else:shutil.copyfile(source,target)
    bundle=prepared/'scheduler_bundle';bundle.mkdir(exist_ok=True)
    module=Path(spec['scheduler_module']);assert sha(module)==spec['scheduler_module_sha256']
    target=bundle/module.name
    if target.exists():assert sha(target)==sha(module)
    else:shutil.copyfile(module,target)
    audit=HERE/'original_long_context_CPU_audit_v1.json';assert json.loads(audit.read_text())['passed']
    spec.update(prepared=str(prepared),scheduler_module=str(target),scheduler_module_sha256=sha(target),
        campaign_driver=str(PERF/'inference_adk_31b_long_context_screen_v2.py'),campaign_driver_sha256=sha(PERF/'inference_adk_31b_long_context_screen_v2.py'),
        long_context_sources_sha256={path:sha(Path(path)) for path in [spec['reference_requests'],spec['b1_reference']['manifest'],spec['b1_reference']['outputs'],spec['b1_reference']['grades']]})
    spec['overrides']['port']=20351
    failure=HERE/'long_context_native_control_failure_grading_v1.json';receipt=json.loads(failure.read_text())
    assert receipt['all_observed_native_answers_correct'] and not receipt['candidate_executed']
    spec.update(preceding_exact_control_failure=str(failure),preceding_exact_control_failure_sha256=sha(failure))
    labels=next(r for r in spec['datasets'] if r['name']=='retrieval')
    spec['long_context_sources_sha256'][labels['path']]=labels['sha256']
    spec['contract']=('Separate functional-quality cohort after v1 exact-old-reference gate failed in serial native retrieval15 '
        '(10versus11tokens) while allfive observed native replies independently pass unchanged public grader; candidate neverran. '
        'Keep v1 failed and retained. Original public quality labels/parser/correctcase obligations unchanged. '
        'Six original correct retrieval12-17,31489prompttokens each,128naturalcap/greedy42. Everyreply passes originalpublic numeric grader and naturalstop; '
        'oldreference token/text equality remains a diagnostic. Candidate and native repeat must match fresh same-engine native '
        'token/text/finish/top5 and5e-4logprob gates, with identical actual generatedwork. '
        'Native serial/isolated6/native serial,1excludedwarmup+6measured each,21total. No promptpadding/forcedgeneration/answers or tests inHTTP. '
        'OriginalQAT/BF16/KVauto/TP1PP6/DP1/UUIDorder/.8/maxseq6/chunk2048/APCoff/V2/context32768/sevenQueueSlots remain. '
        'Use actual completed generatedtoken counts for exact usefulFLOPs/output/decode rates; samephase DRAM/PCIe/power/energy. '
        'Originalretrieval96.10%promptoccupancy, distinct from full32768/nativeSWE/longdecode. No full1501 or sustained600s/50% claim. '
        'Expected~200-300s total from closed182sstartup/nativecontrolfailure;900sbound/22CPU195GiB/Docker16CPU64GiB/'
        'all0-5exclusive/GPU6excluded/no automaticGPU successor. Storage externally restored; nofirmware/resetchange. '
        '3CPUtests including9explicit failure modes and accepted correctnative-output variation plus actualfrozen launch check precede admission.')
    path=HERE/'long_context_spec_v2.json';save(path,spec)
    controller.pipeline.contract(spec);controller.context(spec);controller.answers(spec)
    sys.path.insert(0,str(prepared));loader=importlib.util.spec_from_file_location('long_context_CPU',prepared/'benchmark.py')
    benchmark=importlib.util.module_from_spec(loader);loader.loader.exec_module(benchmark);seen={}
    class Boundary(Exception):pass
    def boundary(args,settings,configure):
        configure(benchmark);benchmark.IMAGE=settings['image']
        config=benchmark.normalize(json.loads((prepared/'run-config.json').read_text())|settings['overrides'],prepared)
        directory=prepared/'CPU_PRIVATE';directory.mkdir(exist_ok=True)
        command=benchmark.docker_command(config,prepared,directory,'CPU_NO_ENGINE')
        assert config['vllm_extra_args'][:-2]==spec['overrides']['vllm_extra_args']
        assert config['vllm_extra_args'][-1]=='inference_31b_request_pipeline.RequestPipelineScheduler'
        assert config['context_length']==32768 and config['pipeline_parallel']==6 and config['tensor_parallel']==1
        assert 'CUDA_VISIBLE_DEVICES='+','.join(spec['serving_gpu_uuids']) in command
        assert json.loads((directory/'request_pipeline_mode.json').read_text())==dict(phase='startup',isolated=False)
        seen.update(actual_frozen_launch_checked=True,initial_mode='native',context_length=32768)
        raise Boundary
    original=controller.pipeline.native.run;controller.pipeline.native.run=boundary
    try:
        try:controller.run(SimpleNamespace(output=prepared/'CPU_NOT_CREATED'),spec)
        except Boundary:pass
        else:raise ValueError('Actual CPU launch boundary not reached')
    finally:controller.pipeline.native.run=original
    cpu=HERE/'long_context_CPU_v2.json';save(cpu,dict(passed=True,controller_unittest_cases=3,
        explicit_failure_modes=9,model_startups=0,HTTP_requests=0,source_sha256=sha(PERF/'inference_adk_31b_long_context_screen_v2.py'),**seen))
    sources=set();pending=[PERF/'inference_adk_31b_long_context_screen_v2.py',PERF/'inference_adk_admitted_campaign.py']
    while pending:
        source=pending.pop()
        if source in sources:continue
        sources.add(source)
        for node in ast.walk(ast.parse(source.read_text())):
            names=[a.name for a in node.names] if isinstance(node,ast.Import) else [node.module] if isinstance(node,ast.ImportFrom) and node.module else []
            for name in names:
                dependency=PERF/(name.split('.')[0]+'.py')
                if dependency.exists():pending.append(dependency)
    sources.update([PERF/'inference_31b_request_pipeline.py',PERF/'test_inference_adk_31b_long_context_screen_v2.py',
        ROOT/'benchmarks/gpu_setup/run.py',path,cpu,audit,failure,Path(__file__).resolve()])
    job=dict(label='adk-31b-original-near32k-isolated-screen-20261018-v2',kind='performance',gpus=list(range(6)),cpu_threads=22,
        worker_threads=1,max_ram_gib=195,timeout_seconds=900,
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(PERF/'inference_adk_admitted_campaign.py'),'--spec',str(path),'--output','{output}'],
        source_sha256={str(p):sha(p) for p in sorted(sources)},decision=spec['contract'])
    validate(job);manifest=HERE/'long_context_job_v2.json';save(manifest,job)
    if admit:
        state=json.loads(subprocess.check_output([sys.executable,str(PERF/'gpu_queue.py'),'status'],text=True))
        assert not state['paused'] and not state['sensing_error']
        subprocess.run([sys.executable,str(PERF/'gpu_queue.py'),'enqueue',str(manifest)],check=True)
    print(json.dumps(dict(prepared=True,admitted=admit,source_pins=len(sources),natural_responses=21,prompt_tokens=31489)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--admit',action='store_true');prepare(parser.parse_args().admit)
