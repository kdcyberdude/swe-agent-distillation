"""Freeze paired native MTP decode admission after actual async CPU proof."""
import argparse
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
import inference_adk_31b_mtp4_decode_pairs as controller


def prepare(admit):
    proof_path = HERE/'MTP4_decode_pairs_installed_CPU_v2.json'
    proof = json.loads(proof_path.read_text()); assert proof['returncode'] == 0
    for source,digest in proof['source_sha256'].items(): assert sha(Path(source)) == digest
    checked = json.loads(proof['stdout'].strip().splitlines()[-1])
    assert checked['passed'] and checked['native_allocator_and_async_callbacks']
    assert checked['native_eligibility_not_bypassed'] and checked['comparisons']['pairs']['paired_batches'] > 0
    assert checked['comparisons']['pairs_mixed']['max_batch_tokens'] == 1024
    old_job = json.loads((HERE/'MTP4_lanes12_job_v4.json').read_text())
    for source,digest in old_job['source_sha256'].items(): assert sha(Path(source)) == digest
    spec = json.loads((HERE/'MTP4_lanes12_spec_v4.json').read_text())
    prepared = Path('/alex/gemma_swe_artifacts/31b_mfu50_20261018/MTP4_decode_pairs_v1')
    prepared.mkdir(exist_ok=True)
    for name,digest in spec['prepared_sources_sha256'].items():
        source = Path(spec['prepared'])/name; assert sha(source) == digest; copy(source,prepared/name)
    old_bundle = Path(spec['scheduler_module']).parent
    bundle = prepared/'scheduler_bundle'; bundle.mkdir(exist_ok=True)
    for source in old_bundle.glob('*.py'): copy(source,bundle/source.name)
    copy(PERF/'inference_31b_mtp4_decode_pairs.py',bundle/'inference_31b_mtp4_decode_pairs.py')
    assert not (bundle/'inference_31b_mtp4_attention_worker.py').exists()
    for key,value in list(spec.items()):
        if key.endswith('_module') and Path(value).parent == old_bundle: spec[key] = str(bundle/Path(value).name)
    driver = PERF/'inference_adk_31b_mtp4_decode_pairs.py'
    spec.update(prepared=str(prepared),campaign_driver=str(driver),campaign_driver_sha256=sha(driver))
    spec['overrides']['port'] = 20771
    with socket.socket() as probe: probe.bind(('127.0.0.1',20771))
    decision = ('One nativeMTP4 decode-pair screen followed only if numerical/positive-dispatch '
        'gates pass by120s native12SWE. Segmentedattention operation6x passesFP64 but original '
        'cross-reference model gate fails LP/top5 drift and one reply at923; it is not used '
        'here. Preserve original target/assistant/nativeattention/Marlin/BF16/QAT/castpreserve1/'
        'otherflags0/standardMTP4/localPP1/embeddingalias/ownhead/KVdonors/TP1PP6DP1/'
        'partition12,12,8,9,7,12/.8VRAM/12slots/2Kbuffers/native1Kdispatch/14336KVreserve/'
        'APCoff/V2/sevenslots/nativeGPUfeedback/cacheA130. Sourceguarded nativeSchedule '
        'changes only waitingfirstsingleton-prefill/runningmax2already-prefilledMTPdecode '
        'admission. Atmost5queries/request; no GEMM/attention/reduction/sampler/verifier '
        'body/precision or nativeasync callback/eligibility modification. A single ready '
        'decode may wait atmost5nativezero-budgetsteps to align a later partner, only '
        'with no waiting/prefill requests; native step advances/eligibility unchanged, '
        '1Kbudget restored even onexception. Original scheduleAST restored on inversion. '
        'Installed actualnative12slot/26114block allocator and async resultcallbacks '
        'complete identical64tokenledgers for six32token requests under singleton/pairs, '
        'and a mixed8193/32case with allprefillsingleton. Virtualoutputs delivered6steps '
        'later; native eligibility asserted, no GPU/model/perf claim from CPU stepcounts. '
        'Fourcontroller/fiveindependentgeometry CPUregressions pass. Original8public/'
        '18serial/concurrent6/serial +6retained crossconfiguration token/text/finish/'
        'top5/5e-4/cache0/preempt0/130choices bind, then require actual2x5decodebatches '
        'with singletonprefills before anyactors. Stopfirstfailure/preserveallbytes, '
        'no numericaltol relaxation. Native12 campaign reuses same129canonical tasks/'
        'order exactlyonce, originalsampling/tools/16384generation/32Kcombinedcap and '
        '120sfixedwindow; originalusefulMFUbounds/prefill/output/acceptance/power/energy/'
        'DRAM/PCIe/commonwindow/wholecold and actualbatch metrics. No fullquality/'
        'native task-quality/600s/allten>50/promotion. Expected350-500s/1000squeuebound/'
        '660scounters/22CPU195GiBhost/Docker16CPU64GiB/exclusive0-5/GPU6excluded, '
        '4GiBplanning/16GiBfreefloor/residentweights/no downloads/copies/cleanup. '
        'Queuechecksadmission/completion/failure,local filesystemcompletionevents.')
    spec['contract'] = decision
    cache = controller.base.mtp.base.base.policy.base.contract(spec)
    sys.path.insert(0,str(prepared))
    loader = importlib.util.spec_from_file_location('MTP4_decode_pairs_launch_CPU',prepared/'benchmark.py')
    benchmark = importlib.util.module_from_spec(loader); loader.loader.exec_module(benchmark)
    controller.configure(benchmark,spec,cache); benchmark.IMAGE = spec['image']
    config = benchmark.normalize(json.loads((prepared/'run-config.json').read_text())|spec['overrides'],prepared)
    private = prepared/'CPU_PRIVATE'; private.mkdir(exist_ok=True)
    command = benchmark.docker_command(config,prepared,private,'CPU_NO_ENGINE')
    extra = config['vllm_extra_args']
    assert extra[extra.index('--scheduler-cls')+1] == controller.SCHEDULER
    assert extra[extra.index('--worker-extension-cls')+1] == controller.base.EXTENSION
    assert extra[extra.index('--max-num-seqs')+1] == '12'
    assert extra[extra.index('--max-num-batched-tokens')+1] == '2048'
    assert extra[extra.index('--max-num-scheduled-tokens')+1] == '1024'
    assert '--profiler-config' not in extra
    assert len(json.loads((private/'cache_control_seed.json').read_text())) == 130
    assert json.loads((private/'request_pipeline_mode.json').read_text()) == dict(phase='MTP4_public_canary',isolated=False)
    assert 'CUDA_VISIBLE_DEVICES='+','.join(spec['serving_gpu_uuids']) in command
    cpu = HERE/'MTP4_decode_pairs_launch_CPU_v1.json'
    save(cpu,dict(passed=True,controller_CPU_tests=4,auditor_CPU_tests=5,
        GPU_devices=0,model_startups=0,command=command,installed_proof=str(proof_path)))
    path = HERE/'MTP4_decode_pairs_spec_v1.json'; save(path,spec)
    sources = set(map(Path,old_job['source_sha256'])) | {driver,path,cpu,proof_path,Path(__file__).resolve(),
        PERF/'inference_31b_mtp4_decode_pairs.py',PERF/'test_inference_adk_31b_mtp4_decode_pairs.py',
        HERE/'probe_MTP4_decode_pairs_CPU.py',HERE/'MTP4_decode_pairs_canary_audit.py',
        HERE/'MTP4_decode_pairs_frozen_audit.py',HERE/'MTP4_decode_pairs_native_audit.py',
        HERE/'test_MTP4_decode_pairs_frozen_audit.py',HERE/'audit_MTP4_decode_pairs.py'}
    job = dict(old_job,label='adk-31b-MTP4-decode-pairs-20261019-v1',timeout_seconds=1000,
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(PERF/'inference_adk_admitted_campaign.py'),
            '--spec',str(path),'--output','{output}'],source_sha256={str(p):sha(p) for p in sorted(sources)},decision=decision)
    validate(job); manifest = HERE/'MTP4_decode_pairs_job_v1.json'; save(manifest,job)
    if admit:
        state = json.loads(subprocess.check_output([sys.executable,str(PERF/'gpu_queue.py'),'status'],text=True))
        assert not state['paused'] and not state['sensing_error'] and not state['orphaned_jobs']
        assert shutil.disk_usage('/alex/gemma_swe_artifacts').free >= 16*2**30
        save(HERE/'MTP4_decode_pairs_queue_admission_v1.json',state)
        subprocess.run([sys.executable,str(PERF/'gpu_queue.py'),'enqueue',str(manifest)],check=True)
    print(json.dumps(dict(prepared=True,admitted=admit,public_responses=8,frozen_responses=18,
        cross_comparisons=6,native_actor_seconds_if_gates_pass=120)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--admit',action='store_true')
    prepare(parser.parse_args().admit)
