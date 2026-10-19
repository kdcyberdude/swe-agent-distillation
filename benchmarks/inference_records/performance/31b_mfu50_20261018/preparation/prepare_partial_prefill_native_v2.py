"""Prepare prefill-first ordering with unchanged paired arithmetic and quality gates."""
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
import inference_adk_31b_partial_prefill_native as controller


def prepare(admit):
    closed = HERE/'prefill_first_native_closed_audit_v1.json'
    previous = json.loads(closed.read_text())
    assert previous['short_prefill_first_native_qualified'] and previous['cross_configuration_frozen_passed']
    assert json.loads((HERE/'value_pairs_operation_closed_audit_v1.json').read_text())['qualified_for_bounded_model_proposal']
    old_job = json.loads((HERE/'prefill_first_native_job_v1.json').read_text())
    for source,digest in old_job['source_sha256'].items(): assert sha(Path(source)) == digest
    spec = json.loads((HERE/'prefill_first_native_spec_v1.json').read_text())
    proof = HERE/'partial_prefill_drafts_installed_CPU_v5.json'
    cpu_proof = json.loads(proof.read_text()); assert cpu_proof['returncode'] == 0
    for source,digest in cpu_proof['source_sha256'].items(): assert sha(Path(source)) == digest
    checks=json.loads(cpu_proof['stdout'].splitlines()[-1])
    assert checks['passed'] and checks['actual_native_scheduler_ignores_partial_drafts'] and checks['inference_tensor_write_preserves_native_inference_mode']
    prepared = Path('/alex/gemma_swe_artifacts/31b_mfu50_20261018/partial_prefill_native_v2')
    prepared.mkdir(exist_ok=True)
    for name,digest in spec['prepared_sources_sha256'].items():
        source = Path(spec['prepared'])/name; assert sha(source) == digest; copy(source,prepared/name)
    old_bundle = Path(spec['scheduler_module']).parent
    bundle = prepared/'scheduler_bundle'; bundle.mkdir(exist_ok=True)
    for source in old_bundle.glob('*.py'): copy(source,bundle/source.name)
    for name in ('inference_31b_mtp4_lanes12_cpu_feedback.py','inference_31b_cpu_feedback.py','inference_31b_mtp4_cpu_feedback.py','inference_31b_value_columns_worker.py','inference_31b_value_columns.py','inference_31b_value_columns_pairs.py','inference_adk_qat_prefill_reuse.py','inference_31b_prefill_first_pairs.py','inference_31b_partial_prefill_worker.py','inference_31b_partial_prefill_drafts.py'):
        copy(PERF/name,bundle/name)
    for key,value in list(spec.items()):
        if key.endswith('_module') and Path(value).parent == old_bundle: spec[key] = str(bundle/Path(value).name)
    driver = PERF/'inference_adk_31b_partial_prefill_native.py'
    additions=('inference_31b_value_columns_worker.py','inference_31b_value_columns.py','inference_31b_value_columns_pairs.py','inference_adk_qat_prefill_reuse.py','inference_31b_prefill_first_pairs.py','inference_31b_partial_prefill_worker.py','inference_31b_partial_prefill_drafts.py')
    spec['value_columns_bundle_sha256']={name:sha(bundle/name) for name in additions}
    spec.update(value_columns_worker_module=str(bundle/'inference_31b_value_columns_worker.py'),value_columns_worker_module_sha256=sha(bundle/'inference_31b_value_columns_worker.py'),prepared=str(prepared),campaign_driver=str(driver),campaign_driver_sha256=sha(driver))
    spec['overrides']['port'] = 20783
    with socket.socket() as probe: probe.bind(('127.0.0.1',20783))
    spec['contract']=(
        'One bounded native12/120s unused-draft screen on the passing prefill-first policy. '
        'Prefill-first original8/18/cross6/CPU3message/KV/cacheA130/fixedcolumn4all6 gates pass; '
        'short native usefulMFU33.1455-49.2111%,5812.92prefill/152.58outputtokens/s remains '
        'below final50. Native current trace shows full1K partial-prefill proposals, whose '
        'native Q-only assistant does no KV writes and whose IDs native scheduler ignores. '
        'Skip only real unfinished singleton<=1K prompt chunks in DP1/noPCP/noMM/no grammar; '
        'strict hostcomputed+scheduled<prompt. Return4zero unused placeholders in the existing '
        'draft buffer. Preserve torch inference-mode, original target sampling,postprocessing,'
        'KV,all3PPfeedback messages, native final/decode/dummy/profile fallback and stateless '
        'sampling keys. Fresh final proposal rebuilds native inputs/all used drafts; native '
        'source/observer wrapper remains pinned. Installed CPU actual Gemma4 fallback reaches '
        'original input-copy boundary for final/decode/dummy/profile/optionalargs; inference '
        'tensor storage and other rows preserved; actual native scheduler discards partial '
        'draft IDs.18guard cases and5controller cases pass, including real private parent chain '
        'and preactor actualskip witness. Earlier failed CPU sourceguard/fixture probes and '
        'their exact sources remain. First GPU attempt failed before requests because wrapper renamed input_batch; '
        'fixed keyword startup call now passes installed-native CPU proof and explicit regression. '
        'Original8public/18frozen/cross6 exact token/text/finish/'
        'top5/5e-4 plus fixedcolumnall6 gates precede actors; failures stop. Independent '
        'audit matches every skipped request/prefill position against scheduled ledger and '
        'frozen original prompt lengths. Preserve native prefill-first/1K/2K/12requests/'
        '7slots/14336reserve/targetQAT/BF16KV/standardMTP4/assistant/verifier/sampler/'
        'cacheA130/TP1PP6DP1/partition/.8VRAM/APCoff/V2. Native129task order/atmostonce/'
        'sampling/tools/16Kreply/4096thinking/32Kcombined/24576compaction stays. Record '
        'MFUbounds,prefill,generation,latency,power,energy,DRAM,PCIe,wholecold and failures. '
        'No arithmetic of used target/draft outputs changes, so no duplicate operation FP64 '
        'run. Crossengine dynamic results are provisional; no fullquality/taskquality/'
        'usefulnear32K/600s/all10>50promotion. Expected350-500s/900outer/660counters/'
        '22CPU195GiBhost/Docker16CPU64GiB/exclusive0-5/GPU6excluded/4GiBplanning/'
        '16GiBfloor/existingweights/no downloads/weightcopies/cleanup. Queue admission/'
        'completion/failure only; local completionevents.')
    cache = controller.parent.parent.parent.base.mtp.base.base.policy.base.contract(spec)
    sys.path.insert(0,str(prepared))
    loader = importlib.util.spec_from_file_location('MTP4_pairs_warmed_launch_CPU',prepared/'benchmark.py')
    benchmark = importlib.util.module_from_spec(loader); loader.loader.exec_module(benchmark)
    controller.configure(benchmark,spec,cache); benchmark.IMAGE = spec['image']
    config = benchmark.normalize(json.loads((prepared/'run-config.json').read_text())|spec['overrides'],prepared)
    private = prepared/'CPU_PRIVATE'; private.mkdir(exist_ok=True)
    command = benchmark.docker_command(config,prepared,private,'CPU_NO_ENGINE'); extra = config['vllm_extra_args']
    assert config.get('measurement_warmup_seconds',0) == 0 and config['minutes'] == 10
    assert extra[extra.index('--scheduler-cls')+1] == controller.parent.SCHEDULER
    assert extra[extra.index('--worker-extension-cls')+1] == controller.EXTENSION
    assert extra[extra.index('--max-num-seqs')+1] == '12' and extra[extra.index('--max-num-scheduled-tokens')+1] == '1024'
    assert len(json.loads((private/'cache_control_seed.json').read_text())) == 130
    cpu = HERE/'partial_prefill_native_launch_CPU_v2.json'
    save(cpu,dict(passed=True,CPU_tests=23,command=command,model_startups=0,GPU_devices=0))
    path = HERE/'partial_prefill_native_spec_v2.json'; save(path,spec)
    sources = set(map(Path,old_job['source_sha256'])) | {driver,path,cpu,closed,proof,Path(__file__).resolve(),
        HERE/'value_pairs_operation_closed_audit_v1.json',HERE/'value_columns_operation_closed_audit_v1.json',
        PERF/'test_inference_adk_31b_partial_prefill_native.py',PERF/'test_inference_31b_partial_prefill_drafts.py',HERE/'probe_partial_prefill_drafts_CPU.py',
        HERE/'audit_partial_prefill_native_v2.py',HERE/'partial_prefill_canary_audit.py',HERE/'prefill_first_frozen_audit.py',HERE/'partial_prefill_discarded_audit.py'}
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
    job = dict(old_job,label='adk-31b-partial-prefill-native-20261019-v2',timeout_seconds=900,
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(PERF/'inference_adk_admitted_campaign.py'),
            '--spec',str(path),'--output','{output}'],source_sha256={str(p):sha(p) for p in sorted(sources)},decision=spec['contract'])
    validate(job); manifest = HERE/'partial_prefill_native_job_v2.json'; save(manifest,job)
    if admit:
        state = json.loads(subprocess.check_output([sys.executable,str(PERF/'gpu_queue.py'),'status'],text=True))
        assert not state['paused'] and not state['sensing_error'] and not state['orphaned_jobs']
        assert shutil.disk_usage(prepared).free >= 16*2**30
        save(HERE/'partial_prefill_native_queue_admission_v2.json',state)
        subprocess.run([sys.executable,str(PERF/'gpu_queue.py'),'enqueue',str(manifest)],check=True)
    print(json.dumps(dict(prepared=True,admitted=admit,native_warmup_seconds=0,native_measured_seconds=120)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--admit',action='store_true')
    prepare(parser.parse_args().admit)
