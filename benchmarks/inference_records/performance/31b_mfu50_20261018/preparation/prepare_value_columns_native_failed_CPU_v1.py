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
import inference_adk_31b_value_columns_native as controller


def prepare(admit):
    closed = HERE/'MTP4_pairs_CPU_closed_audit_v2.json'
    previous = json.loads(closed.read_text())
    assert previous['short_native_pairs_CPU_qualified'] and previous['cross_configuration_frozen_passed']
    assert json.loads((HERE/'value_pairs_operation_closed_audit_v1.json').read_text())['qualified_for_bounded_model_proposal']
    old_job = json.loads((HERE/'MTP4_pairs_CPU_job_v1.json').read_text())
    for source,digest in old_job['source_sha256'].items(): assert sha(Path(source)) == digest
    spec = json.loads((HERE/'MTP4_pairs_CPU_spec_v1.json').read_text())
    proof = HERE/'value_columns_backend_installed_CPU_v2.json'
    cpu_proof = json.loads(proof.read_text()); assert cpu_proof['returncode'] == 0
    for source,digest in cpu_proof['source_sha256'].items(): assert sha(Path(source)) == digest
    prepared = Path('/alex/gemma_swe_artifacts/31b_mfu50_20261018/value_columns_native_v1')
    prepared.mkdir(exist_ok=True)
    for name,digest in spec['prepared_sources_sha256'].items():
        source = Path(spec['prepared'])/name; assert sha(source) == digest; copy(source,prepared/name)
    old_bundle = Path(spec['scheduler_module']).parent
    bundle = prepared/'scheduler_bundle'; bundle.mkdir(exist_ok=True)
    for source in old_bundle.glob('*.py'): copy(source,bundle/source.name)
    for name in ('inference_31b_mtp4_lanes12_cpu_feedback.py','inference_31b_cpu_feedback.py','inference_31b_mtp4_cpu_feedback.py','inference_31b_value_columns_worker.py','inference_31b_value_columns.py','inference_31b_value_columns_pairs.py','inference_adk_qat_prefill_reuse.py'):
        copy(PERF/name,bundle/name)
    for key,value in list(spec.items()):
        if key.endswith('_module') and Path(value).parent == old_bundle: spec[key] = str(bundle/Path(value).name)
    driver = PERF/'inference_adk_31b_value_columns_native.py'
    additions=('inference_31b_value_columns_worker.py','inference_31b_value_columns.py','inference_31b_value_columns_pairs.py','inference_adk_qat_prefill_reuse.py')
    spec['value_columns_bundle_sha256']={name:sha(bundle/name) for name in additions}
    spec['history_bundle_sha256'].update(spec['value_columns_bundle_sha256'])
    spec.update(value_columns_worker_module=str(bundle/'inference_31b_value_columns_worker.py'),value_columns_worker_module_sha256=sha(bundle/'inference_31b_value_columns_worker.py'),prepared=str(prepared),campaign_driver=str(driver),campaign_driver_sha256=sha(driver))
    spec['overrides']['port'] = 20779
    with socket.socket() as probe: probe.bind(('127.0.0.1',20779))
    spec['contract'] = (
        'First prospective native paired31B model/120s integration with exact four-column attention. '
        'Singleton and paired actual-input operation screens pass ALL native BF16 bytes/unchanged '
        'FP64 gates on both architectures; paired near32K speed1.26-1.27x5090/1.117-1.123x4090. '
        'Kernel fixed for entire engine, including CUDA graph capture; no false Python on/off claim. '
        'Change only native2D global512 singleton/pure-pair five-query V/output columns; original '
        'QK/KV traversal/softmax, targetQAT/BF16/KV/native standardMTP4/sampler/verifier/head remain. '
        'Five controller CPU regressions and actual backend16padded-row->10actual-query/scales/'
        'views/worker witness/partial andq1fallback proof pass. Fresh8public/repeat/18sameengine '
        'paired GPU/CPU/GPU feedback histories/cross6retained exact token/text/finish/top5/5e-4 '
        'gates precede actors; same original thresholds, fail stops. Require fixed installed '
        'candidate source and actual paired capture/launch shapes on all6ranks before actor '
        'admission. All3phase names describe feedback only. Native12/120s CPUfeedback retains '
        '129task/order/atmostonce/native sampling/tools/16Kreply/4096thinking/32Kcombined/'
        '24576compaction. Keep1Ksingletonprefill/2Kcompile/7slots/14336KVreserve/cacheA130/'
        'TP1PP6DP1/partition12,12,8,9,7,12/.8VRAM/APCoff/V2. Record accepted usefulMFUbounds/'
        'prefill/generation/power/energy/DRAM/PCIe/pairs/residency/wholecold; raw crossengine '
        'comparison is provisional, no matched kernel gain, fullquality/taskquality/usefulnear32K/'
        '600s/all10>50claim. Operation/CPU evidence cannot establish wholemodel equivalence '
        'or scheduling cost, motivating this bounded gate before expensive fullquality/600s. '
        'Expected350-500s/900outer/660counters/22CPU195GiBhost/Docker16CPU64GiB/exclusive0-5/'
        'GPU6excluded/4GiBplanning/16GiBfloor/existingweights/no downloads/weightcopies/cleanup. '
        'Queue admission/completion/failure only and local completionevents.')
    cache = controller.parent.base.mtp.base.base.policy.base.contract(spec)
    sys.path.insert(0,str(prepared))
    loader = importlib.util.spec_from_file_location('MTP4_pairs_warmed_launch_CPU',prepared/'benchmark.py')
    benchmark = importlib.util.module_from_spec(loader); loader.loader.exec_module(benchmark)
    controller.configure(benchmark,spec,cache); benchmark.IMAGE = spec['image']
    config = benchmark.normalize(json.loads((prepared/'run-config.json').read_text())|spec['overrides'],prepared)
    private = prepared/'CPU_PRIVATE'; private.mkdir(exist_ok=True)
    command = benchmark.docker_command(config,prepared,private,'CPU_NO_ENGINE'); extra = config['vllm_extra_args']
    assert config.get('measurement_warmup_seconds',0) == 0 and config['minutes'] == 10
    assert extra[extra.index('--scheduler-cls')+1] == controller.parent.pairs.SCHEDULER
    assert extra[extra.index('--worker-extension-cls')+1] == controller.EXTENSION
    assert extra[extra.index('--max-num-seqs')+1] == '12' and extra[extra.index('--max-num-scheduled-tokens')+1] == '1024'
    assert len(json.loads((private/'cache_control_seed.json').read_text())) == 130
    cpu = HERE/'value_columns_native_launch_CPU_v1.json'
    save(cpu,dict(passed=True,CPU_tests=5,command=command,model_startups=0,GPU_devices=0))
    path = HERE/'value_columns_native_spec_v1.json'; save(path,spec)
    sources = set(map(Path,old_job['source_sha256'])) | {driver,path,cpu,closed,proof,Path(__file__).resolve(),
        HERE/'value_pairs_operation_closed_audit_v1.json',HERE/'value_columns_operation_closed_audit_v1.json',
        PERF/'test_inference_adk_31b_value_columns_native.py',HERE/'probe_value_columns_backend_CPU.py',
        HERE/'audit_value_columns_native.py',HERE/'value_columns_native_canary_audit.py'}
    sources.update(PERF/name for name in additions)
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
    job = dict(old_job,label='adk-31b-value-columns-native-20261019-v1',timeout_seconds=900,
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(PERF/'inference_adk_admitted_campaign.py'),
            '--spec',str(path),'--output','{output}'],source_sha256={str(p):sha(p) for p in sorted(sources)},decision=spec['contract'])
    validate(job); manifest = HERE/'value_columns_native_job_v1.json'; save(manifest,job)
    if admit:
        state = json.loads(subprocess.check_output([sys.executable,str(PERF/'gpu_queue.py'),'status'],text=True))
        assert not state['paused'] and not state['sensing_error'] and not state['orphaned_jobs']
        assert shutil.disk_usage(prepared).free >= 16*2**30
        save(HERE/'value_columns_native_queue_admission_v1.json',state)
        subprocess.run([sys.executable,str(PERF/'gpu_queue.py'),'enqueue',str(manifest)],check=True)
    print(json.dumps(dict(prepared=True,admitted=admit,native_warmup_seconds=0,native_measured_seconds=120)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--admit',action='store_true')
    prepare(parser.parse_args().admit)
