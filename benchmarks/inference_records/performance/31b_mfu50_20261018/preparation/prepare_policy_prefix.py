"""Prepare two cold engines at one placement for a native-policy prefix screen."""
import argparse
import ast
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys

from prepare_partition import ROOT,HERE,PERF,sha,save
from gpu_queue import validate
import inference_adk_31b_policy_prefix as controller


def copy(source,target):
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():assert sha(target)==sha(source)
    else:shutil.copyfile(source,target)


def prepare(admit):
    proof=HERE/'norm_determinism_closed_audit_v1.json';assert json.loads(proof.read_text())['numerical_screen_passed']
    restore=HERE/'policy_restore_installed_CPU_v2.json';assert json.loads(restore.read_text())['returncode']==0
    driver=PERF/'inference_adk_31b_policy_prefix.py';manifests=[]
    for cold,port in ((0,20385),(1,20387)):
        name='policy_prefix_cold'+str(cold);spec=json.loads((HERE/'prefix_replay_heterogeneous_spec_v1.json').read_text())
        assert 'compile_cache' not in spec and spec['pp_layer_partition']==[12,12,8,9,7,12]
        prepared=Path('/alex/gemma_swe_artifacts/31b_mfu50_20261018')/(name+'_v1');prepared.mkdir(exist_ok=True)
        for relative,digest in spec['prepared_sources_sha256'].items():
            source=Path(spec['prepared'])/relative;assert sha(source)==digest;copy(source,prepared/relative)
        bundle=prepared/'scheduler_bundle';bundle.mkdir(exist_ok=True)
        for key in ('scheduler_module','partition_witness_module','budget_scheduler_module'):
            source=Path(spec[key]);target=bundle/source.name;copy(source,target);spec[key]=str(target)
        witness=bundle/'inference_31b_policy_witness.py';copy(PERF/witness.name,witness)
        spec.update(prepared=str(prepared),campaign_driver=str(driver),campaign_driver_sha256=sha(driver),policy_witness_module=str(witness),policy_witness_module_sha256=sha(witness))
        spec['overrides']['port']=port
        spec['contract']=('Cold engine '+str(cold)+' of two matched native-policy original-prefix diagnostics at the SAME heterogeneous PP partition12,12,8,9,7,12. '
            'Native TORCHINDUCTOR_DETERMINISTIC=1 and TORCHINDUCTOR_BATCH_INVARIANT=1; VLLM_BATCH_INVARIANT=0, global Torch deterministic algorithms unchanged. '
            'Dynamo restores the separate deterministic flag; native codegen deterministic OR batch_invariant is verified by installed source/CPU reproduction and all96 closed operation kernels. '
            'Read actual policy/BF16 dtype and complete60-layer placement on all six workers before and after any quality calls. '
            'Original GSM85/408/340/828-831 whole prefix, repeated at1K/2K/1K effective native caps, serialglobalB1, greedy42, original natural512limit, no warmup before first prefix. '
            'All21 observations retained even if wrong; same-engine and cross-cold token/text/finish comparisons plus unchanged public host grader, cache0/preempt0, nonbinding short batches/seven slots. '
            'Only native compiler policy and read-only observer differ from the retained heterogeneous replay. Model/QAT/BF16 activation+KV/TP1PP6/DP1/UUIDorder/.8/maxseq6/2048capacity/APCoff/32K/V2 unchanged. '
            'Separate private cold caches, no cache seeding, tensor mutation or kernel-source patch. Existing projection/quality failures remain failed. '
            'Two fresh starts are needed to examine startup variation; isolated default RMSNorm also repeated exactly and does not explain full-model failures. '
            'Expected300-400s perengine,21x512=10752maxgeneratedtokens each;900s queuehardbound,22CPU195GiBhost/Docker16CPU64GiB,exclusiveGPUs0-5/GPU6excluded. '
            'Current-boot hardware-counter admission and actual post-end six-board telemetry; no MFU/full1501/all1458-correct/600s qualification or automatic successor. FIFO after live owners and priority jobs.')
        cache=controller.contract(spec);sys.path.insert(0,str(prepared))
        loader=importlib.util.spec_from_file_location('policy_CPU_'+str(cold),prepared/'benchmark.py');benchmark=importlib.util.module_from_spec(loader);loader.loader.exec_module(benchmark)
        controller.configure(benchmark,spec,cache);benchmark.IMAGE=spec['image'];config=benchmark.normalize(json.loads((prepared/'run-config.json').read_text())|spec['overrides'],prepared)
        directory=prepared/'CPU_PRIVATE';directory.mkdir(exist_ok=True);command=benchmark.docker_command(config,prepared,directory,'CPU_NO_ENGINE')
        assert config['vllm_extra_args']==spec['overrides']['vllm_extra_args']+['--scheduler-cls','inference_31b_prefill_budget.BudgetScheduler','--worker-extension-cls',controller.EXTENSION]
        assert config['context_length']==32768 and (config['tensor_parallel'],config['pipeline_parallel'],config['data_parallel'])==(1,6,1)
        assert 'CUDA_VISIBLE_DEVICES='+','.join(spec['serving_gpu_uuids']) in command and 'VLLM_PP_LAYER_PARTITION=12,12,8,9,7,12' in command
        for key,value in controller.POLICY.items():assert command.count(key+'='+value)==1
        assert json.loads((directory/'request_pipeline_mode.json').read_text())==dict(phase='startup',isolated=False)
        cpu=HERE/(name+'_CPU_v1.json');save(cpu,dict(passed=True,controller_tests=4,actual_frozen_launch_checked=True,command=command,model_startups=0,HTTP_requests=0,source_sha256=sha(driver)))
        path=HERE/(name+'_spec_v1.json');save(path,spec);sources=set();pending=[driver,PERF/'inference_adk_admitted_campaign.py',PERF/'inference_31b_policy_witness.py']
        while pending:
            source=pending.pop()
            if source in sources:continue
            sources.add(source)
            for node in ast.walk(ast.parse(source.read_text())):
                modules=[a.name for a in node.names] if isinstance(node,ast.Import) else [node.module] if isinstance(node,ast.ImportFrom) and node.module else []
                for module in modules:
                    dependency=PERF/(module.split('.')[0]+'.py')
                    if dependency.exists():pending.append(dependency)
        sources.update([PERF/'inference_31b_request_pipeline.py',PERF/'inference_31b_prefill_budget.py',PERF/'test_inference_adk_31b_policy_prefix.py',
            ROOT/'benchmarks/gpu_setup/run.py',PERF/'gpu_queue.py',proof,restore,path,cpu,HERE/'prepare_partition.py',Path(__file__).resolve()])
        job=dict(label='adk-31b-policy-prefix-cold'+str(cold)+'-20261018-v1',kind='performance',gpus=list(range(6)),cpu_threads=22,worker_threads=1,max_ram_gib=195,timeout_seconds=900,
            command=[str(ROOT/'benchmarks/.venv/bin/python'),str(PERF/'inference_adk_admitted_campaign.py'),'--spec',str(path),'--output','{output}'],source_sha256={str(p):sha(p) for p in sorted(sources)},decision=spec['contract'])
        validate(job);manifest=HERE/(name+'_job_v1.json');save(manifest,job);manifests.append(manifest)
    if admit:
        state=json.loads(subprocess.check_output([sys.executable,str(PERF/'gpu_queue.py'),'status'],text=True));assert not state['paused'] and not state['sensing_error']
        for path in manifests:subprocess.run([sys.executable,str(PERF/'gpu_queue.py'),'enqueue',str(path)],check=True)
    print(json.dumps(dict(prepared=True,admitted=admit,cold_engines=2,responses_each=21,manifests=list(map(str,manifests)))))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--admit',action='store_true');prepare(parser.parse_args().admit)
