"""Freeze one native31B/5090 fit and original-prefix canary after CPU checks."""
import argparse
import ast
import json
from pathlib import Path
import subprocess
import sys

from prepare_partition import ROOT,HERE,PERF,sha,save
from prepare_policy_prefix import copy
from gpu_queue import UUIDS,validate
import inference_adk_31b_singleton_fit as controller


def prepare(admit):
    version='v2'
    spec=json.loads((HERE/'decode_trace_spec_v1.json').read_text());memory=HERE/'single5090_memory_plan_v1.json';plan=json.loads(memory.read_text())
    reference=HERE/'prefix_replay_heterogeneous_spec_v1.json';reference_spec=json.loads(reference.read_text())
    assert reference_spec['reference_requests']==spec['reference_requests'] and reference_spec['datasets']==spec['datasets']
    spec['b1_reference']=reference_spec['b1_reference']
    qualified=json.loads(Path(spec['b1_reference']['manifest']).read_text())
    assert qualified['native_full_quality_qualified'] and qualified['original_cases']==1501 and qualified['qualified_B1_correct_cases']==1458
    assert plan['proposed']['GPU_UUID']==UUIDS[5] and plan['conditional_remaining_bytes']['0.9']>3*2**30
    prepared=Path('/alex/gemma_swe_artifacts/31b_mfu50_20261018')/('singleton_fit_prepared_'+version);bundle=prepared/'bundle';bundle.mkdir(parents=True,exist_ok=True)
    for source in (PERF/'inference_31b_singleton_witness.py',PERF/'inference_adk_qat_attention_probe.py'):copy(source,bundle/source.name)
    base=HERE.parent/'decode_trace_v1/run/server_config.json';baseline=json.loads(base.read_text());assert baseline['adapters']==[]
    driver=PERF/'inference_adk_31b_singleton_fit.py';command=controller.server_command(baseline['server_command'])
    spec.update(model=spec['overrides']['model_dir'],model_name=spec['overrides']['model'],port=20393,gpu=5,gpu_uuid=UUIDS[5],bundle=str(bundle),
        work='/alex/gemma_swe_artifacts/31b_mfu50_20261018/singleton_fit_'+version,container='gemma31b-singleton-fit-'+version,server_command=command,
        weight_bytes=plan['checkpoint']['bytes'],weight_mtime_ns=plan['checkpoint']['mtime_ns'])
    assert subprocess.check_output(['docker','image','inspect','-f','{{.Id}}',spec['image']],text=True).strip()==spec['image_id']
    pins={str(p):sha(p) for p in (base,memory,reference,Path(spec['model'])/'config.json',Path(spec['reference_requests']),*bundle.glob('*.py'))}
    pins.update(spec['b1_reference']['sha256']);pins.update({r['path']:r['sha256'] for r in spec['datasets']});spec['source_sha256']=pins
    wrapper=HERE/'singleton_wrapper_installed_CPU_v1.json';wrapper_proof=json.loads(wrapper.read_text())
    assert wrapper_proof['returncode']==0 and wrapper_proof['observer_sha256']==sha(PERF/'inference_31b_singleton_witness.py')
    spec['source_sha256'][str(wrapper)]=sha(wrapper)
    spec['contract']=('One native singleton31B fit/quality diagnostic on physicalGPU5/5090 exactUUID, TP1PP1DP1, one sequence,32K,2048prefill,0.9GPUmemory. '
        'OriginalQAT weights/BF16 activation+KV, seed42/APCoff/nativeV2AsyncScheduler/twofeedbackslots/default Inductor policy and parser flags. '
        'Direct native CLI cloned from a retained actual native server command: change PP6->1, maxseq6->1, memory0.8->0.9; remove PP6-only custom scheduler/profiler, add read-only loaded-module observer. '
        'Frozen six-GPU ADK validation/runtime remain unchanged. No source/kernel/precision patch, weight conversion, KV aliasing, cache seed, padding or forcedEOS. '
        'Verify exact device, all60actual layers, actualBF16/KVauto/defaultflags/RunnerV2/two slots and head-embedding weight alias before/after calls. '
        'Original sensitive prefix GSM85/408/340/828-831 twice, natural512/greedy42/globalB1; unchanged public numeric grader and original B1 correct references. Stop first loss or repeat mismatch. '
        'Only after all14 pass, one original31489-token retrieval12/natural128cap to validate actual useful32K allocation and public answer. '
        'Header-only0.9budget leaves3.335GiB before unknown runtime costs, so fit is unproven. Existing deterministic policy failedGSM340 and is not used. '
        'Expected240-500s,900s queuehardbound/660s startup bound; atmost15calls/7296generatedtokens;6CPU48GiBhost/Docker4CPU32GiB/privatecoldcaches. GPU6excluded/FIFO respects other owners. '
        'Single leased-board NVML power/energy/PCIe and server metrics only; no DRAM collection or isolated six-GPU speed/MFU/full1501/no-loss/600s qualification. No automatic GPU successor.')
    # Parse the complete native CLI inside the actual image without constructing
    # a model, loading tensors or exposing any GPU device.
    code=r'''import inspect,json,sys
import vllm.platforms as platforms
from vllm.platforms.cpu import CpuPlatform
platforms._current_platform=CpuPlatform()
from vllm.entrypoints.launchers.cli_args import make_arg_parser
from vllm.utils.argparse_utils import FlexibleArgumentParser
from inference_31b_singleton_witness import SingletonWitness
parser=make_arg_parser(FlexibleArgumentParser())
args=parser.parse_args(json.loads(sys.argv[1]))
print(json.dumps(dict(observed_scheduler=str(args.scheduler_cls),observed_profiler=str(args.profiler_config))))
assert (args.tensor_parallel_size,args.pipeline_parallel_size,args.max_num_seqs,args.max_num_batched_tokens,args.max_model_len)==(1,1,1,2048,32768)
assert args.dtype=='bfloat16' and args.kv_cache_dtype=='auto' and args.gpu_memory_utilization==.9 and args.seed==42
assert args.enable_prefix_caching is False and args.worker_extension_cls=='inference_31b_singleton_witness.SingletonWitness'
assert args.profiler_config.profiler is None and args.profiler_config.max_iterations==0 and args.scheduler_cls is None
from types import SimpleNamespace
from vllm.config import VllmConfig
assert VllmConfig.max_concurrent_batches.fget(SimpleNamespace(parallel_config=SimpleNamespace(pipeline_parallel_size=1),scheduler_config=SimpleNamespace(async_scheduling=True),use_v2_model_runner=True))==2
assert callable(SingletonWitness.gemma31b_singleton_witness)
print(json.dumps(dict(passed=True,model_startups=0,GPU_devices=0,parsed_native_CLI=True,device_default_fixture='Native CpuPlatform for CLI default construction only; no GPU initialization',TP=1,PP=1,maxseq=1,context=32768,dtype=args.dtype,KV=args.kv_cache_dtype,observer_imported=True)))
'''
    cpu=HERE/'singleton_fit_installed_CPU_v4.json'
    if not cpu.exists():
        argv=['docker','run','--rm','--read-only','--tmpfs','/tmp:rw,size=128m','--network','none','--cpus','1','--memory','2g',
            '--mount','type=bind,src='+str(bundle)+',dst=/observer,readonly','-e','PYTHONPATH=/observer','-e','NVIDIA_VISIBLE_DEVICES=void','-e','CUDA_VISIBLE_DEVICES=','-e','OMP_NUM_THREADS=1',
            '--entrypoint','/usr/bin/python3',spec['image'],'-c',code,json.dumps(command[3:])]
        result=subprocess.run(argv,capture_output=True,text=True,timeout=60);save(cpu,dict(command=argv,returncode=result.returncode,stdout=result.stdout,stderr=result.stderr));assert result.returncode==0,result.stderr
    assert json.loads(cpu.read_text())['returncode']==0
    launch=controller.docker_command(spec,Path(spec['work']));assert launch[launch.index('--gpus')+1]=='device='+UUIDS[5]
    assert not any('device=0,1,2,3,4,5' in value for value in launch)
    assert all(part in launch for part in ('type=bind,src='+spec['model']+',dst=/model,readonly','TORCHINDUCTOR_DETERMINISTIC=0','TORCHINDUCTOR_BATCH_INVARIANT=0','VLLM_BATCH_INVARIANT=0'))
    launch_cpu=HERE/('singleton_fit_launch_CPU_'+version+'.json');save(launch_cpu,dict(passed=True,CPU_regressions=4,complete_Docker_command=launch,installed_CLI_sha256=sha(cpu),wrapper_CPU_sha256=sha(wrapper),GPU_devices=0,model_startups=0))
    path=HERE/('singleton_fit_spec_'+version+'.json');save(path,spec);sources=set();pending=[driver,PERF/'inference_31b_singleton_witness.py']
    while pending:
        source=pending.pop()
        if source in sources:continue
        sources.add(source)
        for node in ast.walk(ast.parse(source.read_text())):
            modules=[a.name for a in node.names] if isinstance(node,ast.Import) else [node.module] if isinstance(node,ast.ImportFrom) and node.module else []
            for module in modules:
                dependency=PERF/(module.split('.')[0]+'.py')
                if dependency.exists():pending.append(dependency)
    sources.update([PERF/'test_inference_adk_31b_singleton_fit.py',ROOT/'benchmarks/gpu_setup/run.py',PERF/'gpu_queue.py',path,cpu,launch_cpu,base,memory,wrapper,HERE/'check_singleton_wrapper_CPU.py',HERE/'decode_trace_analysis_v1.json',HERE/'prepare_partition.py',HERE/'prepare_policy_prefix.py',Path(__file__).resolve()])
    job=dict(label='adk-31b-single5090-native-fit-20261018-'+version,kind='diagnostic',gpus=[5],cpu_threads=6,worker_threads=1,max_ram_gib=48,timeout_seconds=900,
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(driver),'--spec',str(path),'--output','{output}'],source_sha256={str(p):sha(p) for p in sorted(sources)},decision=spec['contract'])
    validate(job);manifest=HERE/('singleton_fit_job_'+version+'.json');save(manifest,job)
    if admit:
        state=json.loads(subprocess.check_output([sys.executable,str(PERF/'gpu_queue.py'),'status'],text=True));assert not state['paused'] and not state['sensing_error'] and not state['orphaned_jobs']
        subprocess.run([sys.executable,str(PERF/'gpu_queue.py'),'enqueue',str(manifest)],check=True)
    print(json.dumps(dict(prepared=True,admitted=admit,manifest=str(manifest))))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--admit',action='store_true');prepare(parser.parse_args().admit)
