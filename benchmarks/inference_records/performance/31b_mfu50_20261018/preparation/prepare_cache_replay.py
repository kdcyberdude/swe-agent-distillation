"""Freeze two identical prefix replays whose only treatment is closed cache state."""
import argparse
import ast
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys

from prepare_partition import ROOT,HERE,PERF,sha,save
import inference_adk_31b_cache_replay as controller
from gpu_queue import validate


def prepare(admit):
    seeds=json.loads((HERE/'diagnostic_cache_seeds_CPU_v1.json').read_text())['seeds'];driver=PERF/'inference_adk_31b_cache_replay.py';manifests=[]
    for name,port in [('failed',20369),('passed',20371)]:
        seed_manifest=HERE/('diagnostic_cache_'+name+'_manifest_v1.json');save(seed_manifest,json.loads(Path(seeds[name]['manifest']).read_text()))
        spec=json.loads((HERE/'prefix_replay_heterogeneous_spec_v1.json').read_text());prepared=Path('/alex/gemma_swe_artifacts/31b_mfu50_20261018/cache_replay_'+name+'_v1');prepared.mkdir(exist_ok=True)
        for relative,digest in spec['prepared_sources_sha256'].items():
            source=Path(spec['prepared'])/relative;assert sha(source)==digest;target=prepared/relative;target.parent.mkdir(parents=True,exist_ok=True)
            if target.exists():assert sha(target)==digest
            else:shutil.copyfile(source,target)
        bundle=prepared/'scheduler_bundle';bundle.mkdir(exist_ok=True)
        for key in ('scheduler_module','partition_witness_module','budget_scheduler_module'):
            source=Path(spec[key]);target=bundle/source.name
            if target.exists():assert sha(target)==sha(source)
            else:shutil.copyfile(source,target)
            spec[key]=str(target)
        spec.update(prepared=str(prepared),campaign_driver=str(driver),campaign_driver_sha256=sha(driver),diagnostic_cache_seed={k:seeds[name][k] for k in ('directory','manifest_sha256')});spec['overrides']['port']=port
        spec['contract']=('Causal native compiler-cache replay using '+name+' closed heterogeneous cache. '
            'Both treatments use identical original seven-call GSM85/408/340/828-831 prefixes in1K/2K/1K order,21natural512/greedy42/globalserial responses. '
            'First seven payloads exactly match the original failed canary. All prompts/batches<1K, cap never binds. '
            'SameQAT/BF16activation+KV/TP1PP6/DP1/canonicalUUIDs/.8/maxseq6/2048capacity/APCoff/32K/V2/seven slots and12,12,8,9,7,12 loaded layers. '
            'Only frozen native vLLM/Triton/CUDA cache bytes are seeded into a new private run. No weights/credentials/HFcache changes or old-cache writes. '
            'Manifest hashes every seed file and binds image/placement/closed source. Require actual startup reduction/launch choices to match seed before HTTP; record them again after. '
            'Timing-only tuner metadata is excluded when checking actual launch equality; no arithmetic source is edited. '
            'Observe all21 public grades and exact within-engine repeats, plus same-interval six-board/DRAM/PCIe and actual post-end samples. '
            'Both original failures remain binding; neither cached treatment is promoted. Full1501/all1458no-loss and600s gates remain. '
            'Expected220-380seconds each with cached compile,900secondhardbound,21x512=10752max outputs,22CPU195GiBhost/Docker16CPU64GiB/exclusive0-5/GPU6excluded. '
            'CPU cache comparison shows21actual native launch differences including20reduction layouts; source Python matches. Only a controlled GPU cache replay can establish whether this state reproduces the quality loss. No automatic successor.')
        controller.replay.diagnostic.contract(spec);cache,manifest=controller.cache_contract(spec);sys.path.insert(0,str(prepared));loader=importlib.util.spec_from_file_location('cache_CPU_'+name,prepared/'benchmark.py');benchmark=importlib.util.module_from_spec(loader);loader.loader.exec_module(benchmark)
        # Launch grammar is checked without copying~700MiB into a throwaway CPU
        # directory. Runtime passes the complete validated cache above.
        controller.replay.diagnostic.canary.target.configure(benchmark,spec,dict(directory=cache['directory'],files=[]));benchmark.IMAGE=spec['image'];config=benchmark.normalize(json.loads((prepared/'run-config.json').read_text())|spec['overrides'],prepared)
        directory=prepared/'CPU_PRIVATE';directory.mkdir(exist_ok=True);command=benchmark.docker_command(config,prepared,directory,'CPU_NO_ENGINE')
        assert config['vllm_extra_args'][:-4]==spec['overrides']['vllm_extra_args'] and config['vllm_extra_args'][-4:]==['--scheduler-cls','inference_31b_prefill_budget.BudgetScheduler','--worker-extension-cls','inference_31b_partition_witness.PartitionWitness']
        assert 'CUDA_VISIBLE_DEVICES='+','.join(spec['serving_gpu_uuids']) in command and 'VLLM_PP_LAYER_PARTITION='+','.join(map(str,spec['pp_layer_partition'])) in command
        cpu=HERE/('cache_replay_'+name+'_CPU_v1.json');save(cpu,dict(passed=True,cache_controller_tests=3,prefix_controller_tests=2,actual_frozen_launch_checked=True,model_startups=0,HTTP_requests=0,
            seed_files_verified=len(cache['files']),seed_bytes_verified=sum(r['bytes'] for r in cache['files']),cache_copy_deferred_to_owned_run=True,source_sha256=sha(driver)))
        path=HERE/('cache_replay_'+name+'_spec_v1.json');save(path,spec);sources=set();pending=[driver,PERF/'inference_adk_admitted_campaign.py']
        while pending:
            source=pending.pop()
            if source in sources:continue
            sources.add(source)
            for node in ast.walk(ast.parse(source.read_text())):
                modules=[a.name for a in node.names] if isinstance(node,ast.Import) else [node.module] if isinstance(node,ast.ImportFrom) and node.module else []
                for module in modules:
                    dependency=PERF/(module.split('.')[0]+'.py')
                    if dependency.exists():pending.append(dependency)
        sources.update([PERF/'inference_31b_request_pipeline.py',PERF/'inference_31b_partition_witness.py',PERF/'inference_31b_prefill_budget.py',PERF/'test_inference_adk_31b_cache_replay.py',PERF/'test_inference_adk_31b_prefix_replay.py',
            ROOT/'benchmarks/gpu_setup/run.py',seed_manifest,HERE/'compiler_tuning_variation_CPU_v1.json',HERE/'prefix_replay_closed_audit_v1.json',path,cpu,HERE/'prepare_partition.py',Path(__file__).resolve()])
        job=dict(label='adk-31b-cache-replay-'+name+'-20261018-v1',kind='performance',gpus=list(range(6)),cpu_threads=22,worker_threads=1,max_ram_gib=195,timeout_seconds=900,
            command=[str(ROOT/'benchmarks/.venv/bin/python'),str(PERF/'inference_adk_admitted_campaign.py'),'--spec',str(path),'--output','{output}'],source_sha256={str(p):sha(p) for p in sorted(sources)},decision=spec['contract'])
        validate(job);manifest_path=HERE/('cache_replay_'+name+'_job_v1.json');save(manifest_path,job);manifests.append(manifest_path)
    if admit:
        state=json.loads(subprocess.check_output([sys.executable,str(PERF/'gpu_queue.py'),'status'],text=True));assert not state['paused'] and not state['sensing_error']
        for path in manifests:subprocess.run([sys.executable,str(PERF/'gpu_queue.py'),'enqueue',str(path)],check=True)
    print(json.dumps(dict(prepared=True,admitted=admit,responses_per_engine=21,manifests=list(map(str,manifests)))))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--admit',action='store_true');prepare(parser.parse_args().admit)
