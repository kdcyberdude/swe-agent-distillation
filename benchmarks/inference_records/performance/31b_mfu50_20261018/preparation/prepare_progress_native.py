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
import inference_adk_31b_progress_native as controller
from inference_31b_progress_runtime import patch as patch_runtime


def prepare(admit):
    closed = HERE/'partial_prefill_native_closed_audit_v2.json'
    previous = json.loads(closed.read_text())
    assert previous['short_partial_prefill_native_qualified'] and previous['cross_configuration_frozen_passed']
    assert json.loads((HERE/'value_pairs_operation_closed_audit_v1.json').read_text())['qualified_for_bounded_model_proposal']
    old_job = json.loads((HERE/'partial_prefill_native_job_v2.json').read_text())
    for source,digest in old_job['source_sha256'].items(): assert sha(Path(source)) == digest
    spec = json.loads((HERE/'partial_prefill_native_spec_v2.json').read_text())
    proof = HERE/'step_progress_installed_CPU_v3.json'
    cpu_proof = json.loads(proof.read_text()); assert cpu_proof['returncode'] == 0
    for source,digest in cpu_proof['source_sha256'].items(): assert sha(Path(source)) == digest
    checks=json.loads(cpu_proof['stdout'].splitlines()[-1])
    assert checks['passed'] and checks['all24_virtual_API_token_sequences_conserved'] and checks['original_integer_FLOP_ledger_conserved']
    prepared = Path('/alex/gemma_swe_artifacts/31b_mfu50_20261018/progress_native_v1')
    prepared.mkdir(exist_ok=True)
    for name,digest in spec['prepared_sources_sha256'].items():
        source=Path(spec['prepared'])/name;assert sha(source)==digest
        if name=='runtime.py':
            assert digest==checks['frozen_runtime_source_sha256']
            spec.update(progress_runtime_original=str(source),progress_runtime_original_sha256=digest)
            changed=patch_runtime(source.read_text());target=prepared/name
            if target.exists():assert target.read_text()==changed
            else:target.write_text(changed)
            assert sha(target)==checks['private_runtime_source_sha256']
            spec['prepared_sources_sha256'][name]=sha(target)
        else:copy(source,prepared/name)
    old_bundle = Path(spec['scheduler_module']).parent
    bundle = prepared/'scheduler_bundle'; bundle.mkdir(exist_ok=True)
    for source in old_bundle.glob('*.py'): copy(source,bundle/source.name)
    for name in ('inference_31b_mtp4_lanes12_cpu_feedback.py','inference_31b_cpu_feedback.py','inference_31b_mtp4_cpu_feedback.py','inference_31b_value_columns_worker.py','inference_31b_value_columns.py','inference_31b_value_columns_pairs.py','inference_adk_qat_prefill_reuse.py','inference_31b_prefill_first_pairs.py','inference_31b_partial_prefill_worker.py','inference_31b_partial_prefill_drafts.py','inference_31b_step_progress.py','inference_31b_progress_scheduler.py','inference_31b_step_work.py','inference_31b_progress_runtime.py','inference_31b_progress_ids.py','inference_31b_progress_audit.py'):
        copy(PERF/name,bundle/name)
    for key,value in list(spec.items()):
        if key.endswith('_module') and Path(value).parent == old_bundle: spec[key] = str(bundle/Path(value).name)
    driver = PERF/'inference_adk_31b_progress_native.py'
    additions=('inference_31b_value_columns_worker.py','inference_31b_value_columns.py','inference_31b_value_columns_pairs.py','inference_adk_qat_prefill_reuse.py','inference_31b_prefill_first_pairs.py','inference_31b_partial_prefill_worker.py','inference_31b_partial_prefill_drafts.py','inference_31b_step_progress.py','inference_31b_progress_scheduler.py','inference_31b_step_work.py','inference_31b_progress_runtime.py','inference_31b_progress_ids.py','inference_31b_progress_audit.py')
    spec['value_columns_bundle_sha256']={name:sha(bundle/name) for name in additions}
    spec.update(value_columns_worker_module=str(bundle/'inference_31b_value_columns_worker.py'),value_columns_worker_module_sha256=sha(bundle/'inference_31b_value_columns_worker.py'),prepared=str(prepared),campaign_driver=str(driver),campaign_driver_sha256=sha(driver))
    spec['overrides']['port'] = 20785
    with socket.socket() as probe: probe.bind(('127.0.0.1',20785))
    warm=HERE/'partial_prefill_warmed_closed_audit_v1.json';assert json.loads(warm.read_text())['warmed_partial_prefill_native_qualified']
    spec['contract']=(
        'One bounded native12/120s observation qualification, unchanged passing inference policy. '
        'Closed native600s useful MFU47.3632-52.0943%, all minute call bounds broad31-87%, '
        'cannot resolve strict50/all10. Existing raw logs lack native commit timestamps/API IDs; '
        'another uninstrumented run cannot remove that uncertainty. Add CPU-only schedule/'
        'original callback observations and one response_id field to a private copied frozen '
        'runtime. Surgical runtime inverseAST proves all other code identical; no request or '
        'response mutation. Exact runtime-only contract adapter preserves the original baseline hash for provenance '
        'comparison and verifies the actual patched runtime digest separately at startup; no baseline audit rewritten. '
        'Native original callback results/exceptions remain; 24virtual '
        'sequences/8929prefill/1512decode queries conserve exact original integer target FLOPs. '
        '19pure regressions include exhaustive query-count oracle,firstsample,rejected/cancelled/'
        'boundary/token/clock poison,source-ID conventions;7controller cases include actual '
        'private parent chain and preactor conservation rejection. Installed serving Python '
        'does not contain ADK; frozen budget guard/client-class boundary stubs prove object/'
        'kwargs identity on CPU, actual client IDs remain a GPU screen obligation. Native '
        'frontend/source InputProcessor maps single chat ID+8hex and completionID+0+8hex; '
        'require exact unique mapping. Before actors fresh original8public/18frozen/cross6 '
        'token/text/finish/top5/5e-4 plus cache/KV/CPU3message/columnall6/skip gates, then '
        'new exact26 API token/count/FLOP conservation and causal timestamps. Native actor '
        'finish IDs/usage and all committed steps must conserve original requestFLOPs. '
        'Only completed API requests and fully contained dispatch-to-commit step intervals '
        'earn lower work; draft/rejected/padded/cancelled/unmapped work uncredited. No uniform '
        'prorating,peak/FLOP-definition change or old receipt replacement. New work bounds '
        'must nest inside old call bounds. Actual native physical completion causality relies '
        'on unchanged last-rank/native update contract; no added CUDA event or GPU synchronization. '
        'Preserve prefill-first/column4/discarded partial proposals/CPUfeedback/1K/2K/12requests/'
        '7slots/14336reserve/targetQAT/BF16KV/standardMTP4/assistant/verifier/sampler/cacheA130/'
        'TP1PP6DP1/partition/.8VRAM/APCoff/V2 and original129tasks/order/atmostonce/tools/'
        'sampling/16Kreply/4096thinking/32Kcombined/24576compaction. Record old and new useful '
        'MFU bounds,prefill/decode,power,energy,DRAM,PCIe,latency,wholecold and all failures. '
        'This observation screen does not qualify overhead as zero,600/all10,near32K,fullquality '
        'or taskquality; no50promotion. Expected350-550s/900outer/660counters/22CPU195GiBhost/'
        'Docker16CPU64GiB/exclusive0-5/GPU6excluded/4GiBplanning/16GiBfloor/existingweights/'
        'no downloads/weightcopies/cleanup. Queue admission/completion/failure only; local events.')
    cache = controller.contract(spec)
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
    cpu = HERE/'progress_native_launch_CPU_v1.json'
    save(cpu,dict(passed=True,CPU_tests=26,command=command,model_startups=0,GPU_devices=0))
    path = HERE/'progress_native_spec_v1.json'; save(path,spec)
    sources = set(map(Path,old_job['source_sha256'])) | {driver,path,cpu,closed,proof,Path(__file__).resolve(),
        HERE/'value_pairs_operation_closed_audit_v1.json',HERE/'value_columns_operation_closed_audit_v1.json',
        PERF/'test_inference_adk_31b_progress_native.py',PERF/'test_inference_31b_step_progress.py',HERE/'probe_step_progress_installed_CPU.py',
        warm,HERE/'progress_request_ID_sources_CPU_v1.json',HERE/'audit_progress_native.py',HERE/'progress_native_canary_audit.py',HERE/'prefill_first_frozen_audit.py',HERE/'partial_prefill_discarded_audit.py'}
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
    job = dict(old_job,label='adk-31b-progress-native-20261019-v1',timeout_seconds=900,
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(PERF/'inference_adk_admitted_campaign.py'),
            '--spec',str(path),'--output','{output}'],source_sha256={str(p):sha(p) for p in sorted(sources)},decision=spec['contract'])
    validate(job); manifest = HERE/'progress_native_job_v1.json'; save(manifest,job)
    if admit:
        state = json.loads(subprocess.check_output([sys.executable,str(PERF/'gpu_queue.py'),'status'],text=True))
        assert not state['paused'] and not state['sensing_error'] and not state['orphaned_jobs']
        assert shutil.disk_usage(prepared).free >= 16*2**30
        save(HERE/'progress_native_queue_admission_v1.json',state)
        subprocess.run([sys.executable,str(PERF/'gpu_queue.py'),'enqueue',str(manifest)],check=True)
    print(json.dumps(dict(prepared=True,admitted=admit,native_warmup_seconds=0,native_measured_seconds=120)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--admit',action='store_true')
    prepare(parser.parse_args().admit)
