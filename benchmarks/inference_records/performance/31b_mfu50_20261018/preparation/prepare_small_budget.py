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
import inference_adk_31b_mtp4_small_budget as controller


def prepare(admit):
    closed = HERE/'MTP4_pairs_CPU_closed_audit_v2.json'
    previous = json.loads(closed.read_text())
    assert previous['short_native_pairs_CPU_qualified'] and previous['cross_configuration_frozen_passed']
    old_job = json.loads((HERE/'MTP4_pairs_CPU_job_v1.json').read_text())
    for source,digest in old_job['source_sha256'].items(): assert sha(Path(source)) == digest
    spec = json.loads((HERE/'MTP4_pairs_CPU_spec_v1.json').read_text())
    proof = HERE/'small_budget_native_CPU_v4.json'
    cpu_proof = json.loads(proof.read_text()); assert cpu_proof['returncode'] == 0
    for source,digest in cpu_proof['source_sha256'].items(): assert sha(Path(source)) == digest
    prepared = Path('/alex/gemma_swe_artifacts/31b_mfu50_20261018/small_budget_v1')
    prepared.mkdir(exist_ok=True)
    for name,digest in spec['prepared_sources_sha256'].items():
        source = Path(spec['prepared'])/name; assert sha(source) == digest; copy(source,prepared/name)
    old_bundle = Path(spec['scheduler_module']).parent
    bundle = prepared/'scheduler_bundle'; bundle.mkdir(exist_ok=True)
    for source in old_bundle.glob('*.py'): copy(source,bundle/source.name)
    for name in ('inference_31b_mtp4_lanes12_cpu_feedback.py','inference_31b_cpu_feedback.py','inference_31b_mtp4_cpu_feedback.py','inference_31b_mtp4_small_budget.py'):
        copy(PERF/name,bundle/name)
    for key,value in list(spec.items()):
        if key.endswith('_module') and Path(value).parent == old_bundle: spec[key] = str(bundle/Path(value).name)
    driver = PERF/'inference_adk_31b_mtp4_small_budget.py'
    spec.update(small_budget_module=str(bundle/'inference_31b_mtp4_small_budget.py'),small_budget_module_sha256=sha(bundle/'inference_31b_mtp4_small_budget.py'),prepared=str(prepared),campaign_driver=str(driver),campaign_driver_sha256=sha(driver))
    spec['overrides']['port'] = 20778
    with socket.socket() as probe: probe.bind(('127.0.0.1',20778))
    spec['contract'] = (
        'Prospective bounded prefill service-variance screen, singleton prefills and pure MTP4 decode pairs. '
        'Preserve native2K compiled buffers/native1K configured cap/seven slots/14336KV reservation/12requests/'
        'TP1PP6DP1/cacheA130/QAT/BF16/sampler/verifier. Change actual dispatch cap only to256; '
        'source AST inverse preserves eligibility/callbacks/pairing/rotation, native allocator CPU six/twelve '
        'virtual6step callbacks complete64tokens each and cap restores after exceptions. Native configured '
        'capacity metadata stays1024. Fresh8public/repeats at256 precede same-engine six concurrent '
        'histories1024/256/1024; CPU feedback ON throughout. Original natural2048/greedy42/token/text/'
        'finish/top5/5e-4 and6retained reference gates unchanged; stop before actors on first failure. '
        'Only if all pass, native12/120s at256 with original129task/order/atmostonce/tools/native sampling/'
        '16Kreply/4096thinking/32Kcombined/24576compaction. Independent observer reconstructs original '
        'prompt coverage at phase cap rather than claiming equal chunk geometry. Track useful MFU bounds/'
        'prefill/generation/power/energy/DRAM/PCIe/actualpairs/residency/wholecold; frozen timing gain only '
        'if same original numerical gates pass. No full quality/taskquality/usefulnear32K/600s/50pct claim. '
        'Expected350-550s/900outer/660counters/22CPU195GiBhost/Docker16CPU64GiB/exclusiveGPUs0-5/'
        'GPU6excluded/4GiBplanning/16GiBfloor/existingweights/no downloads/weightcopies/cleanup. '
        'Queuecheck at admission/completion/failure, local filesystem completionevents only.')
    cache = controller.parent.base.mtp.base.base.policy.base.contract(spec)
    sys.path.insert(0,str(prepared))
    loader = importlib.util.spec_from_file_location('MTP4_pairs_warmed_launch_CPU',prepared/'benchmark.py')
    benchmark = importlib.util.module_from_spec(loader); loader.loader.exec_module(benchmark)
    controller.configure(benchmark,spec,cache); benchmark.IMAGE = spec['image']
    config = benchmark.normalize(json.loads((prepared/'run-config.json').read_text())|spec['overrides'],prepared)
    private = prepared/'CPU_PRIVATE'; private.mkdir(exist_ok=True)
    command = benchmark.docker_command(config,prepared,private,'CPU_NO_ENGINE'); extra = config['vllm_extra_args']
    assert config.get('measurement_warmup_seconds',0) == 0 and config['minutes'] == 10
    assert extra[extra.index('--scheduler-cls')+1] == controller.SCHEDULER
    assert extra[extra.index('--worker-extension-cls')+1] == controller.parent.EXTENSION
    assert extra[extra.index('--max-num-seqs')+1] == '12' and extra[extra.index('--max-num-scheduled-tokens')+1] == '1024'
    assert len(json.loads((private/'cache_control_seed.json').read_text())) == 130
    assert json.loads((private/'request_pipeline_mode.json').read_text())['token_budget'] == 256
    cpu = HERE/'small_budget_launch_CPU_v1.json'
    save(cpu,dict(passed=True,CPU_tests=5,command=command,model_startups=0,GPU_devices=0))
    path = HERE/'small_budget_spec_v1.json'; save(path,spec)
    sources = set(map(Path,old_job['source_sha256'])) | {driver,path,cpu,closed,proof,Path(__file__).resolve(),
        PERF/'inference_31b_mtp4_small_budget.py',PERF/'test_inference_adk_31b_mtp4_small_budget.py',
        HERE/'probe_small_budget_native_CPU.py',HERE/'test_small_budget_geometry.py',
        HERE/'audit_small_budget.py',HERE/'small_budget_canary_audit.py',HERE/'small_budget_frozen_audit.py',
        HERE/'small_budget_native_audit.py',HERE/'small_budget_protocol_audit.py'}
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
    job = dict(old_job,label='adk-31b-MTP4-small-budget-20261019-v1',timeout_seconds=900,
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(PERF/'inference_adk_admitted_campaign.py'),
            '--spec',str(path),'--output','{output}'],source_sha256={str(p):sha(p) for p in sorted(sources)},decision=spec['contract'])
    validate(job); manifest = HERE/'small_budget_job_v1.json'; save(manifest,job)
    if admit:
        state = json.loads(subprocess.check_output([sys.executable,str(PERF/'gpu_queue.py'),'status'],text=True))
        assert not state['paused'] and not state['sensing_error'] and not state['orphaned_jobs']
        assert shutil.disk_usage(prepared).free >= 16*2**30
        save(HERE/'small_budget_queue_admission_v1.json',state)
        subprocess.run([sys.executable,str(PERF/'gpu_queue.py'),'enqueue',str(manifest)],check=True)
    print(json.dumps(dict(prepared=True,admitted=admit,native_warmup_seconds=0,native_measured_seconds=120)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--admit',action='store_true')
    prepare(parser.parse_args().admit)
