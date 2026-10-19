"""Bound one same-engine native mixed-history first-sample capture."""
import argparse
import ast
import importlib.util
import json
from pathlib import Path
import shutil
import socket
import subprocess
import sys

from prepare_partition import ROOT,HERE,PERF,sha,save
from prepare_policy_prefix import copy
from gpu_queue import validate
import inference_adk_31b_pipeline_capture as controller


def prepare(admit):
    proof_path=HERE/'pipeline_capture_installed_CPU_v1.json'; proof=json.loads(proof_path.read_text())
    assert proof['returncode']==0
    for f,digest in proof['source_sha256'].items(): assert sha(Path(f))==digest
    old_job=json.loads((HERE/'MTP4_pairs_native_job_v2.json').read_text())
    for f,digest in old_job['source_sha256'].items(): assert sha(Path(f))==digest
    spec=json.loads((HERE/'MTP4_pairs_native_spec_v2.json').read_text())
    prepared=Path('/alex/gemma_swe_artifacts/31b_mfu50_20261018/pipeline_capture_v1');prepared.mkdir(exist_ok=True)
    for name,digest in spec['prepared_sources_sha256'].items():
        source=Path(spec['prepared'])/name; assert sha(source)==digest; copy(source,prepared/name)
    old_bundle=Path(spec['scheduler_module']).parent; bundle=prepared/'scheduler_bundle';bundle.mkdir(exist_ok=True)
    for f in old_bundle.glob('*.py'):copy(f,bundle/f.name)
    worker=PERF/'inference_31b_pipeline_capture.py';copy(worker,bundle/worker.name)
    head_worker=PERF/'inference_31b_first_sample_capture.py';copy(head_worker,bundle/head_worker.name)
    for key,value in list(spec.items()):
        if key.endswith('_module') and Path(value).parent==old_bundle: spec[key]=str(bundle/Path(value).name)
    driver=PERF/'inference_adk_31b_pipeline_capture.py'
    spec.update(prepared=str(prepared),campaign_driver=str(driver),campaign_driver_sha256=sha(driver),
        capture_worker_module=str(bundle/head_worker.name),capture_worker_module_sha256=sha(head_worker),
        pipeline_worker_module=str(bundle/worker.name),pipeline_worker_module_sha256=sha(worker))
    spec['overrides']['port']=20777
    with socket.socket() as probe:probe.bind(('127.0.0.1',20777))
    spec['contract']=(
        'One native first-sample PP-output capture after closed head-boundary experiment '
        'finds BF16 hidden states already differ in all6mixed histories, even a candidate '
        'headM1 case. Do not attempt a head-only fix. Observe each original native '
        'GPUModelRunner.execute_model return outside compiled graphs, after actual '
        'execute_model_state assignment; return identical original output object. '
        'No model/kernel/precision/sampler/verifier/RNG change. Dummy and empty calls '
        'must not read stale state. Six CPU tests cover real query offsets versus '
        'head offsets, padded rows, invalid mapping, output identity, dummy/empty '
        'exclusion and controller guards. Actual installed native empty-branch '
        'dispatch proves output identity and immutable execute source. Existing '
        'head sampler/gather proof remains binding. Fresh original8public/repeats/'
        'cacheA/nativeMTP then6serial+6native mixed original2048cap/greedy42/top5/'
        '5e-4gate; unchanged retained6reference before mixed. Preserve numerical '
        'failure and stop; no actors. Capture first completed-prefill query row '
        'perrequest/phase on each of6ranks (72rows), rank0prompttokenID, all last '
        'prompt positions, plus original pre-head/logit capture. Validate every '
        'request/API mapping, sourcehash and exact rank5output/prehead identity '
        'before identifying the first affected PP output. No individual kernel '
        'cause, quality or performance claim from stage differences alone. '
        'Copies synchronize this diagnostic, not serving performance. All native '
        'HistoryBudget6/physical2K/effective1K/TP1PP6DP1/7slots/partition/'
        'QAT/BF16/cast1/otherflags0/standardMTP4/cacheA130/assistant/shareddonors/'
        'nativeGPUfeedback/Marlin/attention/APCoff remain. No full1501/no-loss/'
        'taskquality/near32K/600/allten/50pct promotion. Expected250-350s/'
        '900outerbound/660counters/22CPU195GiBhost/Docker16CPU64GiB/'
        'exclusive0-5/GPU6excluded/FIFO/residentweights/4GiBplanning/16GiBfloor/'
        'no downloads/weightcopies/cleanup. Queuechecks admission/completion/failure only.')
    cache=controller.base.history.policy.base.contract(spec)
    sys.path.insert(0,str(prepared));loader=importlib.util.spec_from_file_location('first_sample_launch_CPU',prepared/'benchmark.py')
    benchmark=importlib.util.module_from_spec(loader);loader.loader.exec_module(benchmark)
    controller.configure(benchmark,spec,cache);benchmark.IMAGE=spec['image']
    config=benchmark.normalize(json.loads((prepared/'run-config.json').read_text())|spec['overrides'],prepared)
    private=prepared/'CPU_PRIVATE';private.mkdir(exist_ok=True)
    command=benchmark.docker_command(config,prepared,private,'CPU_NO_ENGINE');args=config['vllm_extra_args']
    assert args[args.index('--scheduler-cls')+1]==controller.base.mtp.SCHEDULER
    assert args[args.index('--worker-extension-cls')+1]==controller.EXTENSION
    assert args[args.index('--max-num-seqs')+1]=='6' and '--max-num-scheduled-tokens' not in args
    assert args[args.index('--max-num-batched-tokens')+1]=='2048'
    assert len(json.loads((private/'cache_control_seed.json').read_text()))==130
    cpu=HERE/'pipeline_capture_launch_CPU_v1.json';save(cpu,dict(passed=True,CPU_tests=6,installed_proof=str(proof_path),command=command,GPU_devices=0,model_startups=0))
    path=HERE/'pipeline_capture_spec_v1.json';save(path,spec)
    sources=set(map(Path,old_job['source_sha256'])) | {driver,worker,head_worker,path,cpu,proof_path,Path(__file__).resolve(),
        PERF/'test_inference_31b_pipeline_capture.py',PERF/'test_inference_adk_31b_pipeline_capture.py',
        HERE/'probe_pipeline_capture_native_CPU.py',HERE/'pipeline_capture_canary_audit.py',HERE/'audit_pipeline_capture.py',HERE/'first_sample_installed_native_CPU_v3.json',HERE/'first_sample_capture_closed_audit_v2.json',
        HERE/'compare_first_sample_capture_CPU.py',HERE/'compare_pipeline_capture_CPU.py',HERE/'MTP4_warmed_shape_cadence_CPU_v2.json'}
    pending,seen=[driver],set()
    while pending:
        source=pending.pop()
        if source in seen:continue
        seen.add(source)
        for node in ast.walk(ast.parse(source.read_text())):
            names=[a.name for a in node.names] if isinstance(node,ast.Import) else [node.module] if isinstance(node,ast.ImportFrom) and node.module else []
            for name in names:
                f=PERF/(name.split('.')[0]+'.py')
                if f.exists():
                    sources.add(f)
                    if f not in seen:pending.append(f)
    job=dict(old_job,label='adk-31b-pipeline-capture-20261019-v1',timeout_seconds=900,
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(PERF/'inference_adk_admitted_campaign.py'),'--spec',str(path),'--output','{output}'],
        source_sha256={str(f):sha(f) for f in sorted(sources)},decision=spec['contract'])
    validate(job);manifest=HERE/'pipeline_capture_job_v1.json';save(manifest,job)
    if admit:
        state=json.loads(subprocess.check_output([sys.executable,str(PERF/'gpu_queue.py'),'status'],text=True))
        assert not state['paused'] and not state['sensing_error'] and not state['orphaned_jobs']
        assert shutil.disk_usage(prepared).free>=16*2**30
        save(HERE/'pipeline_capture_queue_admission_v1.json',state)
        subprocess.run([sys.executable,str(PERF/'gpu_queue.py'),'enqueue',str(manifest)],check=True)
    print(json.dumps(dict(prepared=True,admitted=admit,public_responses=8,frozen_responses=12,actors=0)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--admit',action='store_true')
    prepare(parser.parse_args().admit)
