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
import inference_adk_31b_value_columns_profile as controller


def prepare(admit):
    closed = HERE/'value_columns_native_closed_audit_v1.json'
    previous = json.loads(closed.read_text())
    assert previous['short_value_columns_native_qualified'] and previous['cross_configuration_frozen_passed']
    old_job=json.loads((HERE/'value_columns_native_job_v1.json').read_text())
    for source,digest in old_job['source_sha256'].items():assert sha(Path(source))==digest
    spec=json.loads((HERE/'value_columns_native_spec_v1.json').read_text())
    proof=HERE/'value_columns_profile_installed_CPU_v1.json'
    cpu_proof=json.loads(proof.read_text());assert cpu_proof['returncode']==0
    for source,digest in cpu_proof['source_sha256'].items():assert sha(Path(source))==digest
    checks=json.loads(cpu_proof['stdout'].splitlines()[-1])
    assert checks['six_balanced_NVTX_ranges'] and checks['proposal_argument_identity_passed'] and checks['proposal_failure_passed']
    trace=json.loads((HERE/'cast_decode_profile_spec_v1.json').read_text())
    spec.update({key:trace[key] for key in ('nsys_root','nsys_launcher_sha256')})
    assert sha(Path(spec['nsys_root'])/'bin/nsys')==spec['nsys_launcher_sha256']
    prepared = Path('/alex/gemma_swe_artifacts/31b_mfu50_20261018/value_columns_profile_v1')
    prepared.mkdir(exist_ok=True)
    for name,digest in spec['prepared_sources_sha256'].items():
        source = Path(spec['prepared'])/name; assert sha(source) == digest; copy(source,prepared/name)
    old_bundle = Path(spec['scheduler_module']).parent
    bundle = prepared/'scheduler_bundle'; bundle.mkdir(exist_ok=True)
    for source in old_bundle.glob('*.py'): copy(source,bundle/source.name)
    for name in ('inference_31b_mtp4_lanes12_cpu_feedback.py','inference_31b_cpu_feedback.py','inference_31b_mtp4_cpu_feedback.py','inference_31b_value_columns_worker.py','inference_31b_value_columns.py','inference_31b_value_columns_pairs.py','inference_adk_qat_prefill_reuse.py','inference_31b_value_columns_profile_worker.py','inference_31b_mtp4_profile_worker.py'):
        copy(PERF/name,bundle/name)
    for key,value in list(spec.items()):
        if key.endswith('_module') and Path(value).parent == old_bundle: spec[key] = str(bundle/Path(value).name)
    driver = PERF/'inference_adk_31b_value_columns_profile.py'
    additions=('inference_31b_value_columns_worker.py','inference_31b_value_columns.py','inference_31b_value_columns_pairs.py','inference_adk_qat_prefill_reuse.py','inference_31b_value_columns_profile_worker.py','inference_31b_mtp4_profile_worker.py')
    spec['value_columns_bundle_sha256']={name:sha(bundle/name) for name in additions}
    spec.update(value_columns_worker_module=str(bundle/'inference_31b_value_columns_worker.py'),value_columns_worker_module_sha256=sha(bundle/'inference_31b_value_columns_worker.py'),prepared=str(prepared),campaign_driver=str(driver),campaign_driver_sha256=sha(driver))
    spec['overrides']['port'] = 20780
    with socket.socket() as probe: probe.bind(('127.0.0.1',20780))
    spec['contract'] = (
        'One diagnostic CUDA/NVTX trace during actual native12-agent CPU-feedback inference. '
        'The closed four-column model run passes all8public/18frozen/cross6/cacheA130/KV/'
        'three-message transport/actual paired installation/hardware gates;120s useful MFU '
        '20.1781-34.7184%,3558.9prefill/113.63generationtok/s/1826.11W remains below50. '
        'Old trace used singletonM5 with native GPUfeedback, so it cannot identify the current '
        'pairedM10/CPUfeedback/four-column critical path. Operation/short evidence does not '
        'justify another600s qualification run. Preserve all native inputs/targetQAT/BF16/'
        'standardMTP4/verifier/sampler/cacheA130/1Kprefill/2Kcompile/12slots/7pipeline/'
        '14336KVreserve/TP1PP6DP1/partition/APCoff and original actor/task/longreply contract. '
        'Original NVTX wrappers delegate targethead/assistanthead/proposal without tensor '
        'changes; installed CPU actualM10/M2 head identity, original failures, balanced ranges '
        'and native CPUfeedback/column/profile witness MRO checks pass; four controller '
        'regressions include real private run chain and stop/failure restoration. Fresh original '
        '8/18/cross6 and all-rank paired installation gates still precede actors. Profiler arms '
        'only inside native actor campaign after CPUfeedback enable; existing native delay256/'
        'max32/cudaProfilerApi/Nsight graph-node tracing. Actual NVTX/API/device/call/context '
        'joins must prove M10 and measured acceptance/residency coverage, with kernel/head/'
        'proposal/communication/idle spans.120s actors retain native sampling/tools/16Kreply/'
        '4096thinking/32Kcombined/24576compaction and original129task order/atmostonce. '
        'Profile timings/MFU are diagnostic only: no matched gain/fullquality/taskquality/'
        'usefulnear32K/600s/all10>50promotion. Expected350-550s/1000outer/660counters/'
        '22CPU195GiBhost/Docker16CPU64GiB/exclusive0-5/GPU6excluded/4GiBplanning/'
        '16GiBfloor/existingweights/no downloads/weightcopies/cleanup. Local completionevents '
        'and queue admission/completion/failure checks only.')
    cache = controller.parent.parent.base.mtp.base.base.policy.base.contract(spec)
    sys.path.insert(0,str(prepared))
    loader = importlib.util.spec_from_file_location('MTP4_pairs_warmed_launch_CPU',prepared/'benchmark.py')
    benchmark = importlib.util.module_from_spec(loader); loader.loader.exec_module(benchmark)
    controller.configure(benchmark,spec,cache); benchmark.IMAGE = spec['image']
    config = benchmark.normalize(json.loads((prepared/'run-config.json').read_text())|spec['overrides'],prepared)
    private = prepared/'CPU_PRIVATE'; private.mkdir(exist_ok=True)
    command = benchmark.docker_command(config,prepared,private,'CPU_NO_ENGINE'); extra = config['vllm_extra_args']
    assert config.get('measurement_warmup_seconds',0) == 0 and config['minutes'] == 10
    assert extra[extra.index('--scheduler-cls')+1] == controller.parent.parent.pairs.SCHEDULER
    assert extra[extra.index('--worker-extension-cls')+1] == controller.EXTENSION
    assert extra[extra.index('--max-num-seqs')+1] == '12' and extra[extra.index('--max-num-scheduled-tokens')+1] == '1024'
    assert len(json.loads((private/'cache_control_seed.json').read_text())) == 130
    assert '--capture-range=cudaProfilerApi' in command and '--cuda-graph-trace=node' in command
    assert command[command.index('--entrypoint')+1]=='/nsys/bin/nsys'
    assert json.loads(extra[extra.index('--profiler-config')+1])==controller.PROFILER
    cpu = HERE/'value_columns_profile_launch_CPU_v1.json'
    save(cpu,dict(passed=True,CPU_tests=4,command=command,model_startups=0,GPU_devices=0))
    path = HERE/'value_columns_profile_spec_v1.json'; save(path,spec)
    sources = set(map(Path,old_job['source_sha256'])) | {driver,path,cpu,closed,proof,Path(__file__).resolve(),
        HERE/'value_pairs_operation_closed_audit_v1.json',HERE/'value_columns_operation_closed_audit_v1.json',
        PERF/'test_inference_adk_31b_value_columns_profile.py',HERE/'probe_value_columns_profile_CPU.py',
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
    job = dict(old_job,label='adk-31b-value-columns-profile-20261019-v1',timeout_seconds=1000,
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(PERF/'inference_adk_admitted_campaign.py'),
            '--spec',str(path),'--output','{output}'],source_sha256={str(p):sha(p) for p in sorted(sources)},decision=spec['contract'])
    validate(job); manifest = HERE/'value_columns_profile_job_v1.json'; save(manifest,job)
    if admit:
        state = json.loads(subprocess.check_output([sys.executable,str(PERF/'gpu_queue.py'),'status'],text=True))
        assert not state['paused'] and not state['sensing_error'] and not state['orphaned_jobs']
        assert shutil.disk_usage(prepared).free >= 16*2**30
        save(HERE/'value_columns_profile_queue_admission_v1.json',state)
        subprocess.run([sys.executable,str(PERF/'gpu_queue.py'),'enqueue',str(manifest)],check=True)
    print(json.dumps(dict(prepared=True,admitted=admit,native_warmup_seconds=0,native_measured_seconds=120)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--admit',action='store_true')
    prepare(parser.parse_args().admit)
