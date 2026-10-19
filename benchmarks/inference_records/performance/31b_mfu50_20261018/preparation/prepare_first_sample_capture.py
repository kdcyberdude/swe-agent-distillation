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
import inference_adk_31b_first_sample_capture as controller


def prepare(admit):
    proof_path=HERE/'first_sample_installed_native_CPU_v3.json'; proof=json.loads(proof_path.read_text())
    assert proof['returncode']==0
    for f,digest in proof['source_sha256'].items(): assert sha(Path(f))==digest
    old_job=json.loads((HERE/'MTP4_pairs_native_job_v2.json').read_text())
    for f,digest in old_job['source_sha256'].items(): assert sha(Path(f))==digest
    spec=json.loads((HERE/'MTP4_pairs_native_spec_v2.json').read_text())
    prepared=Path('/alex/gemma_swe_artifacts/31b_mfu50_20261018/first_sample_capture_v2');prepared.mkdir(exist_ok=True)
    for name,digest in spec['prepared_sources_sha256'].items():
        source=Path(spec['prepared'])/name; assert sha(source)==digest; copy(source,prepared/name)
    old_bundle=Path(spec['scheduler_module']).parent; bundle=prepared/'scheduler_bundle';bundle.mkdir(exist_ok=True)
    for f in old_bundle.glob('*.py'):copy(f,bundle/f.name)
    worker=PERF/'inference_31b_first_sample_capture.py';copy(worker,bundle/worker.name)
    for key,value in list(spec.items()):
        if key.endswith('_module') and Path(value).parent==old_bundle: spec[key]=str(bundle/Path(value).name)
    driver=PERF/'inference_adk_31b_first_sample_capture.py'
    spec.update(prepared=str(prepared),campaign_driver=str(driver),campaign_driver_sha256=sha(driver),
        capture_worker_module=str(bundle/worker.name),capture_worker_module_sha256=sha(worker))
    spec['overrides']['port']=20776
    with socket.socket() as probe:probe.bind(('127.0.0.1',20776))
    spec['contract']=(
        'One read-only first generated-sample capture: original8public/repeat, then6serial '
        'and6native mixed original histories with natural2048cap/greedy42/top5/original '
        '5e-4 frozen gate. A numerical failure remains a failure and stops this diagnostic; '
        'no third replay phase or actors. Serial6 must also match unchanged retained '
        'cacheA references before mixed requests. Actual first-completed-prefill sampler '
        'rows are mapped by native InputBatch.req_ids/cu_num_logits_np and checked against '
        'API reply IDs. Save original BF16 pre-head inputs and native BF16/FP32 logits '
        'without changing dtype or values, at most6requests perphase/12capturefiles. '
        'GPUModelRunner.sample and model.compute_logits instance wrappers delegate native '
        'methods and return exact original objects; all methods restored afterwards. '
        'Ten targeted CPU tests and installed nativeCPU sampler/gather dispatch with '
        '0/4drafts ×BF16/FP32logits pass exact output/count identity/RNG and actual filehashes. '
        'The earlier33.89-36.84warmed policy used mixed prefill/decode up to5requests; '
        'later18.51-23.35policy keeps singletonprefills/purepairs, so actorcount alone '
        'cannot explain the difference. Closed replies do not contain hidden states: '
        'one bounded capture is needed to locate the first local difference before/'
        'inside/after the target logits path. Do not assume head cause, alter thresholds '
        'or promote mixed batching. Same original native HistoryBudgetScheduler6requests/'
        'physical2K/effective1K/TP1PP6DP1/7slots/partition12,12,8,9,7,12/APCoff/V2/'
        'QAT/BF16/cast1/otherflags0/standardMTP4/assistant/embedalias/ownhead/donors/'
        'nativeGPUfeedback/attention/Marlin/cacheA130. No precision/kernel/sampler/verifier '
        'change. Captures synchronize execution: no serving timing/MFU/energy gain claim. '
        'Native public/runtime/source/cache/placement and full job power/counter closure '
        'still required. Input/logit tensor comparison isCPU-only. No full1501/no-loss/'
        'native taskquality/near32K/600/allten/50pct promotion. Expected250-350s/'
        '900outerbound/660counters/22CPU195GiBhost/Docker16CPU64GiB/exclusive0-5/'
        'GPU6excluded/FIFO/residentweights/4GiBplanning/16GiBfloor/no downloads/'
        'weightcopies/cleanup. Queuechecks admission/completion/failure only.')
    cache=controller.history.policy.base.contract(spec)
    sys.path.insert(0,str(prepared));loader=importlib.util.spec_from_file_location('first_sample_launch_CPU',prepared/'benchmark.py')
    benchmark=importlib.util.module_from_spec(loader);loader.loader.exec_module(benchmark)
    controller.configure(benchmark,spec,cache);benchmark.IMAGE=spec['image']
    config=benchmark.normalize(json.loads((prepared/'run-config.json').read_text())|spec['overrides'],prepared)
    private=prepared/'CPU_PRIVATE';private.mkdir(exist_ok=True)
    command=benchmark.docker_command(config,prepared,private,'CPU_NO_ENGINE');args=config['vllm_extra_args']
    assert args[args.index('--scheduler-cls')+1]==controller.mtp.SCHEDULER
    assert args[args.index('--worker-extension-cls')+1]==controller.EXTENSION
    assert args[args.index('--max-num-seqs')+1]=='6' and '--max-num-scheduled-tokens' not in args
    assert args[args.index('--max-num-batched-tokens')+1]=='2048'
    assert len(json.loads((private/'cache_control_seed.json').read_text()))==130
    cpu=HERE/'first_sample_launch_CPU_v2.json';save(cpu,dict(passed=True,CPU_tests=10,installed_proof=str(proof_path),command=command,GPU_devices=0,model_startups=0))
    path=HERE/'first_sample_spec_v2.json';save(path,spec)
    sources=set(map(Path,old_job['source_sha256'])) | {driver,worker,path,cpu,proof_path,Path(__file__).resolve(),
        PERF/'test_inference_31b_first_sample_capture.py',PERF/'test_inference_adk_31b_first_sample_capture.py',
        HERE/'probe_first_sample_native_CPU.py',HERE/'first_sample_canary_audit.py',HERE/'audit_first_sample_capture.py',
        HERE/'compare_first_sample_capture_CPU.py',HERE/'MTP4_warmed_shape_cadence_CPU_v2.json'}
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
    job=dict(old_job,label='adk-31b-first-sample-capture-20261019-v2',timeout_seconds=900,
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(PERF/'inference_adk_admitted_campaign.py'),'--spec',str(path),'--output','{output}'],
        source_sha256={str(f):sha(f) for f in sorted(sources)},decision=spec['contract'])
    validate(job);manifest=HERE/'first_sample_job_v2.json';save(manifest,job)
    if admit:
        state=json.loads(subprocess.check_output([sys.executable,str(PERF/'gpu_queue.py'),'status'],text=True))
        assert not state['paused'] and not state['sensing_error'] and not state['orphaned_jobs']
        assert shutil.disk_usage(prepared).free>=16*2**30
        save(HERE/'first_sample_queue_admission_v2.json',state)
        subprocess.run([sys.executable,str(PERF/'gpu_queue.py'),'enqueue',str(manifest)],check=True)
    print(json.dumps(dict(prepared=True,admitted=admit,public_responses=8,frozen_responses=12,actors=0)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--admit',action='store_true')
    prepare(parser.parse_args().admit)
