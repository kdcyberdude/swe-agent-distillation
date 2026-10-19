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
import inference_adk_31b_mtp4_pairs_warmed as controller


def prepare(admit):
    closed = HERE/'MTP4_pairs_native_closed_audit_v2.json'
    previous = json.loads(closed.read_text())
    assert previous['short_native_pairs_qualified'] and previous['native_pair_batches'] > 0
    old_job = json.loads((HERE/'MTP4_pairs_native_job_v2.json').read_text())
    for source,digest in old_job['source_sha256'].items(): assert sha(Path(source)) == digest
    spec = json.loads((HERE/'MTP4_pairs_native_spec_v2.json').read_text())
    controller.pairs.retained_numerics(spec)
    prepared = Path('/alex/gemma_swe_artifacts/31b_mfu50_20261018/MTP4_pairs_warmed600_v1')
    prepared.mkdir(exist_ok=True)
    for name,digest in spec['prepared_sources_sha256'].items():
        source = Path(spec['prepared'])/name; assert sha(source) == digest; copy(source,prepared/name)
    old_bundle = Path(spec['scheduler_module']).parent
    bundle = prepared/'scheduler_bundle'; bundle.mkdir(exist_ok=True)
    for source in old_bundle.glob('*.py'): copy(source,bundle/source.name)
    for key,value in list(spec.items()):
        if key.endswith('_module') and Path(value).parent == old_bundle: spec[key] = str(bundle/Path(value).name)
    driver = PERF/'inference_adk_31b_mtp4_pairs_warmed.py'
    spec.update(prepared=str(prepared),campaign_driver=str(driver),campaign_driver_sha256=sha(driver))
    spec['overrides']['port'] = 20774
    with socket.socket() as probe: probe.bind(('127.0.0.1',20774))
    spec['contract'] = (
        'One native12 paired300s warmup+600s measurement, not an arithmetic change. Closed '
        'native120 passes fresh8/cacheA130/nativeMTP/KV/placement/hardware with1929 actual2x5 '
        'batches, but startup16.60-31.16%MFU/maxprompt11117 cannot characterize warmed long '
        'histories or the600/all10 target. Cheaper same-engine26/cross6 exact controls and '
        'native120 already closed; reuse them unchanged rather than rerun. Fresh original '
        'public8/repeat/nativeMTP/cacheA/loadedplacement/KV gates mandatory before actors. '
        'No responses or timings copied. Nine targeted CPU tests cover actual12lane '
        '300+600boundary, observer clock excludes canaries, configuration/binding restoration. '
        'Original129canonicaltasks/order/atmostonce/native sampling/tools/16Kreply/4096thinking/'
        '32Kcombined/compaction24576 preserved. Same singleton1K prefills/atmost2puredecode '
        'requests≤5queries/atmost5native alignment empties/2Kcompilecapacity/12slots/'
        'native14336KVreserve/V2/sevenbatches/TP1PP6DP1/partition12,12,8,9,7,12/.8VRAM/'
        'QAT/BF16/cast1/otherflags0/standardMTP4/assistant/ownhead/embedalias/KVdonors/'
        'nativeGPUfeedback/attention/Marlin/APCoff; no precision, sampler, verifier, kernel '
        'or scheduler changes from qualified paired run. Measure accepted API usefulMFU '
        'with unchanged1124.1TFreference, alltenminutes, uncachedprefill/output/actuallong '
        'context/replies/draftacceptance/power/energy/DRAM/PCIe/wholecold. All control, '
        'crossing/rejected/draft/padding work excluded from accepted useful lower bound. '
        'No full1501/no-loss/native taskquality/near32K orgoal completion until independent '
        'qualification. Wholecold excludes earlier retained validation; no matchedgain '
        'claim. Expected1050-1200s/1600outerbound/1100counterbound/22CPU195GiBhost/'
        'Docker16CPU64GiB/exclusive0-5/GPU6excluded/FIFO/owners respected. Existingweights '
        'and boundedcache/output only/4GiBplanning/16GiBfreefloor, no downloads/copies/'
        'cleanup. Queuechecks admission/completion/failure; local completionevent only.')
    cache = controller.pairs.base.mtp.base.base.policy.base.contract(spec)
    sys.path.insert(0,str(prepared))
    loader = importlib.util.spec_from_file_location('MTP4_pairs_warmed_launch_CPU',prepared/'benchmark.py')
    benchmark = importlib.util.module_from_spec(loader); loader.loader.exec_module(benchmark)
    controller.configure(benchmark,spec,cache); benchmark.IMAGE = spec['image']
    config = benchmark.normalize(json.loads((prepared/'run-config.json').read_text())|spec['overrides'],prepared)
    private = prepared/'CPU_PRIVATE'; private.mkdir(exist_ok=True)
    command = benchmark.docker_command(config,prepared,private,'CPU_NO_ENGINE'); extra = config['vllm_extra_args']
    assert config['measurement_warmup_seconds'] == 300 and config['minutes'] == 10
    assert extra[extra.index('--scheduler-cls')+1] == controller.pairs.pairs.SCHEDULER
    assert extra[extra.index('--worker-extension-cls')+1] == controller.pairs.base.EXTENSION
    assert extra[extra.index('--max-num-seqs')+1] == '12' and extra[extra.index('--max-num-scheduled-tokens')+1] == '1024'
    assert len(json.loads((private/'cache_control_seed.json').read_text())) == 130
    cpu = HERE/'MTP4_pairs_warmed_launch_CPU_v1.json'
    save(cpu,dict(passed=True,CPU_tests=9,command=command,model_startups=0,GPU_devices=0))
    path = HERE/'MTP4_pairs_warmed_spec_v1.json'; save(path,spec)
    sources = set(map(Path,old_job['source_sha256'])) | {driver,path,cpu,closed,Path(__file__).resolve(),
        PERF/'test_inference_adk_31b_mtp4_pairs_warmed.py',PERF/'test_inference_adk_31b_mtp4_lanes12_warmed.py',
        HERE/'audit_MTP4_pairs_warmed.py',HERE/'MTP4_pairs_warmed_native_audit.py'}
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
    job = dict(old_job,label='adk-31b-MTP4-pairs-warmed600-20261019-v1',timeout_seconds=1600,
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(PERF/'inference_adk_admitted_campaign.py'),
            '--spec',str(path),'--output','{output}'],source_sha256={str(p):sha(p) for p in sorted(sources)},decision=spec['contract'])
    validate(job); manifest = HERE/'MTP4_pairs_warmed_job_v1.json'; save(manifest,job)
    if admit:
        state = json.loads(subprocess.check_output([sys.executable,str(PERF/'gpu_queue.py'),'status'],text=True))
        assert not state['paused'] and not state['sensing_error'] and not state['orphaned_jobs']
        assert shutil.disk_usage(prepared).free >= 16*2**30
        save(HERE/'MTP4_pairs_warmed_queue_admission_v1.json',state)
        subprocess.run([sys.executable,str(PERF/'gpu_queue.py'),'enqueue',str(manifest)],check=True)
    print(json.dumps(dict(prepared=True,admitted=admit,native_warmup_seconds=300,native_measured_seconds=600)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--admit',action='store_true')
    prepare(parser.parse_args().admit)
