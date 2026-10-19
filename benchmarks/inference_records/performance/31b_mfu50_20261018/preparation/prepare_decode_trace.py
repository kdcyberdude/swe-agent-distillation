"""Freeze one bounded decode trace using the already passing isolated scheduler."""
import argparse
import ast
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

from prepare_partition import ROOT,HERE,PERF,sha,save
from prepare_policy_prefix import copy
from gpu_queue import validate
import inference_adk_31b_decode_trace as controller


def prepare(admit):
    spec=json.loads((HERE/'request_pipeline_spec_v2.json').read_text());prepared=Path('/alex/gemma_swe_artifacts/31b_mfu50_20261018/decode_trace_v1');prepared.mkdir(exist_ok=True)
    for relative,digest in spec['prepared_sources_sha256'].items():
        source=Path(spec['prepared'])/relative;assert sha(source)==digest;copy(source,prepared/relative)
    source=Path(spec['scheduler_module']);target=prepared/'scheduler_bundle'/source.name;copy(source,target)
    proof=HERE/'request_pipeline_closed_audit_v2.json';launcher=HERE/'decode_trace_launcher_CPU_v1.json';assert json.loads(launcher.read_text())['returncode']==0
    driver=PERF/'inference_adk_31b_decode_trace.py';nsys=Path('/home/kd/.local/opt/nvidia/nsight-systems/2026.3.2')
    spec.update(prepared=str(prepared),scheduler_module=str(target),campaign_driver=str(driver),campaign_driver_sha256=sha(driver),
        isolated_short_audit=str(proof),isolated_short_audit_sha256=sha(proof),nsys_root=str(nsys),nsys_launcher_sha256=sha(nsys/'bin/nsys'))
    spec['overrides']['port']=20391
    spec['contract']=('One deliberately admitted CUDA decode trace of the previously passing request-isolated policy, original equal10-layer PP6 placement and default compiler policy. '
        'No use or promotion of the failed deterministic-policy quality trial. Earlier native per-step evidence has82.4% empty dispatches; deleting empties would violate pending FIFO/feedback dependencies. '
        'Existing traces do not cover a complete passing current-topology decode interval. Need actual per-rank compute/transfer/NCCL/host ordering before another scheduling or kernel change. '
        'Reuse the unchanged54-response frozen match/native repeat gate and3 warmups: native serial18histories / isolated6 independent requests18histories / native serial18histories. '
        'Original real growing prompts, fixed128greedy42/top5/5e-4/cache0/preempt0 are a timing/trace diagnostic, not natural-stop functional or useful-near32K qualification. '
        'NativeQAT/BF16 activation+KV/TP1PP6/DP1/canonicalUUIDorder/.8/maxseq6/2048/APCoff/32K/V2/seven slots; no precision/kernel/reduction/source arithmetic edit. '
        'Arm one cudaProfilerApi range after excluded isolated warmup; delay256 worker iterations then capture at most32, node CUDA graphs, cuda/nvtx/nccl/osrt; CPU sampling/context-switch off, no kill, completed SQLite export required. '
        'Actual annotations must establish decode coverage and all six ranks; Nsight SM activity/NCCL spins are not useful MFU or compute occupancy. Profiled timing is not a new performance qualification. '
        'Expected500-750s including cold model/compile;900shardbound,57x128=7296fixed generated tokens,22CPU195GiBhost/Docker16CPU64GiB/exclusiveGPUs0-5/GPU6excluded. '
        'Current-boot hardware counters and actual post-end board samples; raw trace/SQLite/caches external, lightweight closed evidence retained. FIFO after priority owners; no full1501/no-loss/600s promotion or automatic successor.')
    cache=controller.contract(spec);assert cache is None
    sys.path.insert(0,str(prepared));loader=importlib.util.spec_from_file_location('decode_trace_CPU',prepared/'benchmark.py');benchmark=importlib.util.module_from_spec(loader);loader.loader.exec_module(benchmark)
    controller.configure(benchmark,spec,cache);benchmark.IMAGE=spec['image'];config=benchmark.normalize(json.loads((prepared/'run-config.json').read_text())|spec['overrides'],prepared)
    private=prepared/'CPU_PRIVATE';private.mkdir(exist_ok=True);command=benchmark.docker_command(config,prepared,private,'CPU_NO_ENGINE')
    extra=config['vllm_extra_args'];assert extra[:-4]==spec['overrides']['vllm_extra_args'] and extra[-4:-1]==['--scheduler-cls','inference_31b_request_pipeline.RequestPipelineScheduler','--profiler-config'] and json.loads(extra[-1])==controller.PROFILER
    assert command[-3:]==['python3','/reproduction/runtime.py','serve'] and command[command.index('--entrypoint')+1]=='/nsys/bin/nsys'
    assert 'CUDA_VISIBLE_DEVICES='+','.join(spec['serving_gpu_uuids']) in command and command.count('--capture-range-end=repeat:1:async')==1
    assert not any('TORCHINDUCTOR_DETERMINISTIC=' in v or 'TORCHINDUCTOR_BATCH_INVARIANT=' in v or 'VLLM_PP_LAYER_PARTITION=' in v for v in command)
    cpu=HERE/'decode_trace_frozen_launch_CPU_v1.json';save(cpu,dict(passed=True,CPU_regressions_previously_passed=3,installed_launcher_sha256=sha(launcher),actual_frozen_launch_checked=True,command=command,model_startups=0,HTTP_requests=0))
    path=HERE/'decode_trace_spec_v1.json';save(path,spec);sources=set();pending=[driver,PERF/'inference_adk_admitted_campaign.py']
    while pending:
        source=pending.pop()
        if source in sources:continue
        sources.add(source)
        for node in ast.walk(ast.parse(source.read_text())):
            modules=[a.name for a in node.names] if isinstance(node,ast.Import) else [node.module] if isinstance(node,ast.ImportFrom) and node.module else []
            for module in modules:
                dependency=PERF/(module.split('.')[0]+'.py')
                if dependency.exists():pending.append(dependency)
    sources.update([PERF/'inference_31b_request_pipeline.py',PERF/'test_inference_adk_31b_decode_trace.py',PERF/'gpu_queue.py',ROOT/'benchmarks/gpu_setup/run.py',path,cpu,proof,launcher,HERE/'prepare_partition.py',HERE/'prepare_policy_prefix.py',Path(__file__).resolve()])
    job=dict(label='adk-31b-isolated-decode-trace-20261018-v1',kind='performance',gpus=list(range(6)),cpu_threads=22,worker_threads=1,max_ram_gib=195,timeout_seconds=900,
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(PERF/'inference_adk_admitted_campaign.py'),'--spec',str(path),'--output','{output}'],source_sha256={str(p):sha(p) for p in sorted(sources)},decision=spec['contract'])
    validate(job);manifest=HERE/'decode_trace_job_v1.json';save(manifest,job)
    if admit:
        state=json.loads(subprocess.check_output([sys.executable,str(PERF/'gpu_queue.py'),'status'],text=True));assert not state['paused'] and not state['sensing_error'] and not state['orphaned_jobs']
        subprocess.run([sys.executable,str(PERF/'gpu_queue.py'),'enqueue',str(manifest)],check=True)
    print(json.dumps(dict(prepared=True,admitted=admit,manifest=str(manifest))))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--admit',action='store_true');prepare(parser.parse_args().admit)
