"""Prepare a bounded matched twelve-slot CPU transport screen."""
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
import inference_adk_31b_mtp4_pairs_cpu as controller


def prepare(admit):
    closed = HERE/'MTP4_pairs_native_closed_audit_v2.json'
    previous = json.loads(closed.read_text())
    assert previous['short_native_pairs_qualified'] and previous['native_pair_batches'] > 0
    old_job = json.loads((HERE/'MTP4_pairs_native_job_v2.json').read_text())
    for source,digest in old_job['source_sha256'].items(): assert sha(Path(source)) == digest
    spec = json.loads((HERE/'MTP4_pairs_native_spec_v2.json').read_text())
    proof = HERE/'MTP4_lanes12_CPU_feedback_native_consumer_CPU_v1.json'
    cpu_proof = json.loads(proof.read_text()); assert cpu_proof['returncode'] == 0
    for source,digest in cpu_proof['source_sha256'].items(): assert sha(Path(source)) == digest
    prepared = Path('/alex/gemma_swe_artifacts/31b_mfu50_20261018/MTP4_pairs_CPU_v1')
    prepared.mkdir(exist_ok=True)
    for name,digest in spec['prepared_sources_sha256'].items():
        source = Path(spec['prepared'])/name; assert sha(source) == digest; copy(source,prepared/name)
    old_bundle = Path(spec['scheduler_module']).parent
    bundle = prepared/'scheduler_bundle'; bundle.mkdir(exist_ok=True)
    for source in old_bundle.glob('*.py'): copy(source,bundle/source.name)
    for name in ('inference_31b_mtp4_lanes12_cpu_feedback.py','inference_31b_cpu_feedback.py','inference_31b_mtp4_cpu_feedback.py'):
        copy(PERF/name,bundle/name)
    for key,value in list(spec.items()):
        if key.endswith('_module') and Path(value).parent == old_bundle: spec[key] = str(bundle/Path(value).name)
    driver = PERF/'inference_adk_31b_mtp4_pairs_cpu.py'
    spec.update(prepared=str(prepared),campaign_driver=str(driver),campaign_driver_sha256=sha(driver))
    spec['overrides']['port'] = 20775
    with socket.socket() as probe: probe.bind(('127.0.0.1',20775))
    spec['contract'] = (
        'One paired native GPU/CPU/GPU six-history replay then native12/120s CPU feedback. '
        'No arithmetic/precision change: inherit the screened three-message methods; native '
        'constructor capacity guard6->12 only, actualCPU proof restores AST identity and '
        'checks native twelve-slot generation/abort/draftmapping including11/reversed12/'
        'stalegens/needmasks, native6pendingqueue, allthree inferencebuffer drains, FIFO and '
        'failure propagation. Four controller and two independent geometry/protocol tests '
        'pass. Retain original8public/repeats/18token-text-finish-top5-5e-4 gates and '
        '6retained crossconfiguration exact references. Allthree phases now6concurrent '
        'paired native requests; only CPU feedback toggles in middle. Actual2x5 witnesses '
        'required in everyphase, singletonprefills unchanged; source-derived private observer '
        'predicate permits only puredecode≤5queries and preserves all response comparisons. '
        'No imported live source/global mutation outside this private process. Native '
        'sampler/verifier/assistant/targetQAT/BF16/kernel body/cacheA130/12requestslots/'
        '2Kcompile/native1K/14336KVreserve/7slots/TP1PP6DP1/partition/APCoff/V2 unchanged. '
        'Require all5receivers consume exact sample/count/draft messages with no native GPU '
        'feedback mixed into CPU phase. Original129task/order/atmostonce/12actorlanes/'
        'native sampling/tools/16Kreply/4096thinking/32Kcombined/compaction24576 unchanged. '
        'Record accepted usefulMFUbounds/prefill/generation/power/energy/DRAM/PCIe/'
        'actualresidentrequests/paircounts/wholecold; compare only identical frozen phases '
        'for short transport gain, no dynamic matchedgain/full1501/native taskquality/'
        'useful32K/600/all10/50pct promotion. Expected350-500s/900outerbound/660counters/'
        '22CPU195GiBhost/Docker16CPU64GiB/exclusive0-5/GPU6excluded/4GiBplanning/'
        '16GiBfloor/existingweights/no downloads/copies/cleanup. Queuechecks only '
        'admission/completion/failure, filesystem completionevents. Preparedwhile prior '
        'GPUjob active; separate admission must check current owners/resources.')
    cache = controller.base.mtp.base.base.policy.base.contract(spec)
    sys.path.insert(0,str(prepared))
    loader = importlib.util.spec_from_file_location('MTP4_pairs_warmed_launch_CPU',prepared/'benchmark.py')
    benchmark = importlib.util.module_from_spec(loader); loader.loader.exec_module(benchmark)
    controller.configure(benchmark,spec,cache); benchmark.IMAGE = spec['image']
    config = benchmark.normalize(json.loads((prepared/'run-config.json').read_text())|spec['overrides'],prepared)
    private = prepared/'CPU_PRIVATE'; private.mkdir(exist_ok=True)
    command = benchmark.docker_command(config,prepared,private,'CPU_NO_ENGINE'); extra = config['vllm_extra_args']
    assert config.get('measurement_warmup_seconds',0) == 0 and config['minutes'] == 10
    assert extra[extra.index('--scheduler-cls')+1] == controller.pairs.SCHEDULER
    assert extra[extra.index('--worker-extension-cls')+1] == controller.EXTENSION
    assert extra[extra.index('--max-num-seqs')+1] == '12' and extra[extra.index('--max-num-scheduled-tokens')+1] == '1024'
    assert len(json.loads((private/'cache_control_seed.json').read_text())) == 130
    cpu = HERE/'MTP4_pairs_CPU_launch_CPU_v1.json'
    save(cpu,dict(passed=True,CPU_tests=6,command=command,model_startups=0,GPU_devices=0))
    path = HERE/'MTP4_pairs_CPU_spec_v1.json'; save(path,spec)
    sources = set(map(Path,old_job['source_sha256'])) | {driver,path,cpu,closed,proof,HERE/'check_MTP4_lanes12_CPU_feedback_native.py',Path(__file__).resolve(),
        PERF/'test_inference_adk_31b_mtp4_pairs_cpu.py',PERF/'test_inference_adk_31b_mtp4_lanes12_warmed.py',
        HERE/'audit_MTP4_pairs_CPU.py',HERE/'MTP4_pairs_CPU_canary_audit.py',HERE/'MTP4_pairs_CPU_frozen_audit.py',HERE/'MTP4_pairs_CPU_protocol_audit.py'}
    pending,seen = [driver],set()
    while pending:
        source = pending.pop()
        if source in seen: continue
        seen.add(source)
        for node in ast.walk(ast.parse(source.read_text())):
            names = [a.name for a in node.names] if isinstance(node,ast.Import) else [node.module] if isinstance(node,ast.ImportFrom) and node.module else []
            for name in names:
                dependency = PERF/(name.split('.')[0]+'.py')
                if dependency.exists():
                    sources.add(dependency)
                    if dependency not in seen: pending.append(dependency)
    job = dict(old_job,label='adk-31b-MTP4-pairs-CPU-20261019-v1',timeout_seconds=900,
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(PERF/'inference_adk_admitted_campaign.py'),
            '--spec',str(path),'--output','{output}'],source_sha256={str(p):sha(p) for p in sorted(sources)},decision=spec['contract'])
    validate(job); manifest = HERE/'MTP4_pairs_CPU_job_v1.json'; save(manifest,job)
    if admit:
        state = json.loads(subprocess.check_output([sys.executable,str(PERF/'gpu_queue.py'),'status'],text=True))
        assert not state['paused'] and not state['sensing_error'] and not state['orphaned_jobs']
        assert shutil.disk_usage(prepared).free >= 16*2**30
        save(HERE/'MTP4_pairs_CPU_queue_admission_v1.json',state)
        subprocess.run([sys.executable,str(PERF/'gpu_queue.py'),'enqueue',str(manifest)],check=True)
    print(json.dumps(dict(prepared=True,admitted=admit,native_warmup_seconds=0,native_measured_seconds=120)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--admit',action='store_true')
    prepare(parser.parse_args().admit)
