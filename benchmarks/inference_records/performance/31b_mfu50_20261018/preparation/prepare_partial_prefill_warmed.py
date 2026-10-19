"""One warmed600 diagnostic after closed exact pairing and native120 controls."""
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
import inference_adk_31b_partial_prefill_warmed as controller


def prepare(admit):
    closed = HERE/'partial_prefill_native_closed_audit_v2.json'
    previous = json.loads(closed.read_text())
    assert previous['short_partial_prefill_native_qualified'] and previous['discarded_draft_work']['qualified']
    old_job = json.loads((HERE/'partial_prefill_native_job_v2.json').read_text())
    for source,digest in old_job['source_sha256'].items(): assert sha(Path(source)) == digest
    spec = json.loads((HERE/'partial_prefill_native_spec_v2.json').read_text())
    prepared = Path('/alex/gemma_swe_artifacts/31b_mfu50_20261018/partial_prefill_warmed600_v1')
    prepared.mkdir(exist_ok=True)
    for name,digest in spec['prepared_sources_sha256'].items():
        source = Path(spec['prepared'])/name; assert sha(source) == digest; copy(source,prepared/name)
    old_bundle = Path(spec['scheduler_module']).parent
    bundle = prepared/'scheduler_bundle'; bundle.mkdir(exist_ok=True)
    for source in old_bundle.glob('*.py'): copy(source,bundle/source.name)
    for key,value in list(spec.items()):
        if key.endswith('_module') and Path(value).parent == old_bundle: spec[key] = str(bundle/Path(value).name)
    driver = PERF/'inference_adk_31b_partial_prefill_warmed.py'
    spec.update(prepared=str(prepared),campaign_driver=str(driver),campaign_driver_sha256=sha(driver),
        retained_partial_prefill_audit=str(closed),retained_partial_prefill_audit_sha256=sha(closed),
        retained_partial_prefill_spec=str(HERE/'partial_prefill_native_spec_v2.json'),retained_partial_prefill_spec_sha256=sha(HERE/'partial_prefill_native_spec_v2.json'))
    spec['overrides']['port'] = 20784
    with socket.socket() as probe: probe.bind(('127.0.0.1',20784))
    spec['contract']=(
        'One native12-agent300s warmup+600s fixed measurement for the closed partial-prefill '
        'draft policy. Require completed original8public/18frozen/cross6/actualcolumnall6/'
        'cacheA130/KV/nativeCPU3message/discarded-ledger short gate first, preserving all '
        'source pins and exact copied helper hashes. Short startup/growing histories cannot '
        'characterize useful near32K,longreplies or all10 sustained MFUwindows; a second short '
        'screen would not resolve that. Reuse unchanged18/cross6 controls; fresh8public/repeat '
        'and nativeMTP/cache/placement/KV gates still precede actors. No old replies/timings '
        'copied into new engine. Seven controller regressions cover unchanged launch,900s '
        'boundaries/observerclock/privatebindings and CPUfeedback drain on failure. Preserve '
        'prefill-first/column4/discarded unfinished1K draft work/CPU3messages/native final/'
        'decode proposals/target sampling/QAT/BF16KV/standardMTP4/verifier/sampler/cacheA130/'
        'TP1PP6DP1/partition/.8VRAM/APCoff/V2/2Kcompile/1Kdispatch/12requests/7slots/'
        '14336reserve. Original129tasks/order/atmostonce/native actor sampling/tools/'
        '16Koutput/4096thinking/32Kcombined/24576compaction remain. Measure useful accepted '
        'FLOP bounds/1124.1TFreference,all10minutes,prefill,generation,power,energy,DRAM,PCIe,'
        'latency,actualcontexts/replies/taskoutcomes and wholecold. Independently reconstruct '
        'every omitted draft position/metadata from actual scheduler ledger; require actual '
        'columnpairedall6 installation/shape witnesses with retained replay proof/native3payloadconsumption/no preemption/fullcoverage. '
        'Crossing/rejected/draft/padding work earns no conservative credit. Full1501/no-loss/'
        'native taskquality/usefulnear32K/all10>50 are not assumed; no promotion until separately '
        'qualified. Expected1050-1200s/1600outer/1100counters/22CPU195GiBhost/Docker16CPU64GiB/'
        'exclusive0-5/GPU6excluded/4GiBplanning/16GiBfloor/existingweights/no downloads/'
        'weightcopies/cleanup. Queue admission/completion/failure only; local completionevents.')
    controller.retained(spec)
    cache = controller.BASE.mtp.base.base.policy.base.contract(spec)
    sys.path.insert(0,str(prepared))
    loader = importlib.util.spec_from_file_location('MTP4_pairs_warmed_launch_CPU',prepared/'benchmark.py')
    benchmark = importlib.util.module_from_spec(loader); loader.loader.exec_module(benchmark)
    controller.configure(benchmark,spec,cache); benchmark.IMAGE = spec['image']
    config = benchmark.normalize(json.loads((prepared/'run-config.json').read_text())|spec['overrides'],prepared)
    private = prepared/'CPU_PRIVATE'; private.mkdir(exist_ok=True)
    command = benchmark.docker_command(config,prepared,private,'CPU_NO_ENGINE'); extra = config['vllm_extra_args']
    assert config['measurement_warmup_seconds'] == 300 and config['minutes'] == 10
    assert extra[extra.index('--scheduler-cls')+1] == controller.candidate.parent.SCHEDULER
    assert extra[extra.index('--worker-extension-cls')+1] == controller.candidate.EXTENSION
    assert extra[extra.index('--max-num-seqs')+1] == '12' and extra[extra.index('--max-num-scheduled-tokens')+1] == '1024'
    assert len(json.loads((private/'cache_control_seed.json').read_text())) == 130
    cpu = HERE/'partial_prefill_warmed_launch_CPU_v1.json'
    save(cpu,dict(passed=True,CPU_tests=7,command=command,model_startups=0,GPU_devices=0))
    path = HERE/'partial_prefill_warmed_spec_v1.json'; save(path,spec)
    sources = set(map(Path,old_job['source_sha256'])) | {driver,path,cpu,closed,Path(__file__).resolve(),
        PERF/'test_inference_adk_31b_partial_prefill_warmed.py',PERF/'test_inference_adk_31b_mtp4_lanes12_warmed.py',
        HERE/'audit_partial_prefill_warmed.py',HERE/'partial_prefill_warmed_discarded_audit.py',HERE/'MTP4_pairs_warmed_native_audit.py',
        HERE/'partial_prefill_warmed_admission_decision_v1.json',HERE/'partial_prefill_discarded_auditor_CPU_v1.json',HERE/'probe_partial_prefill_discarded_auditor_CPU.py'}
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
    job = dict(old_job,label='adk-31b-partial-prefill-warmed600-20261019-v1',timeout_seconds=1600,
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(PERF/'inference_adk_admitted_campaign.py'),
            '--spec',str(path),'--output','{output}'],source_sha256={str(p):sha(p) for p in sorted(sources)},decision=spec['contract'])
    validate(job); manifest = HERE/'partial_prefill_warmed_job_v1.json'; save(manifest,job)
    if admit:
        state = json.loads(subprocess.check_output([sys.executable,str(PERF/'gpu_queue.py'),'status'],text=True))
        assert not state['paused'] and not state['sensing_error'] and not state['orphaned_jobs']
        assert shutil.disk_usage(prepared).free >= 16*2**30
        save(HERE/'partial_prefill_warmed_queue_admission_v1.json',state)
        subprocess.run([sys.executable,str(PERF/'gpu_queue.py'),'enqueue',str(manifest)],check=True)
    print(json.dumps(dict(prepared=True,admitted=admit,native_warmup_seconds=300,native_measured_seconds=600)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--admit',action='store_true')
    prepare(parser.parse_args().admit)
