"""Admit bounded native12 after reusing unchanged, closed exact pair controls."""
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
import inference_adk_31b_mtp4_pairs_native as controller


def prepare(admit):
    numerical = HERE/'MTP4_decode_pairs_numerical_recovery_CPU_v1.json'
    proof_path = HERE/'MTP4_decode_pairs_installed_CPU_v3.json'
    proof = json.loads(proof_path.read_text()); assert proof['returncode'] == 0
    for source,digest in proof['source_sha256'].items(): assert sha(Path(source)) == digest
    native = json.loads(proof['stdout'].strip().splitlines()[-1])['comparisons']['pairs12']
    assert native['completed_requests'] == 12 and native['all_requests_completed64_native_output_tokens'] and native['paired_batches'] > 0
    old_path = HERE/'MTP4_decode_pairs_job_v1.json'; old_job = json.loads(old_path.read_text())
    original_probe = HERE/'probe_MTP4_decode_pairs_CPU.py'
    for source,digest in old_job['source_sha256'].items():
        if Path(source) == original_probe:
            frozen = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/adk-31b-MTP4-decode-pairs-20261019-v1/sources'/digest
            assert sha(frozen) == digest
        else: assert sha(Path(source)) == digest
    spec = json.loads((HERE/'MTP4_decode_pairs_spec_v1.json').read_text())
    spec.update(retained_pair_numerics=str(numerical),retained_pair_numerics_sha256=sha(numerical))
    controller.retained_numerics(spec)
    prepared = Path('/alex/gemma_swe_artifacts/31b_mfu50_20261018/MTP4_pairs_native_v2'); prepared.mkdir(exist_ok=True)
    for name,digest in spec['prepared_sources_sha256'].items():
        source = Path(spec['prepared'])/name; assert sha(source) == digest; copy(source,prepared/name)
    old_bundle = Path(spec['scheduler_module']).parent
    bundle = prepared/'scheduler_bundle'; bundle.mkdir(exist_ok=True)
    for source in old_bundle.glob('*.py'): copy(source,bundle/source.name)
    assert sha(bundle/'inference_31b_mtp4_decode_pairs.py') == sha(PERF/'inference_31b_mtp4_decode_pairs.py')
    assert not (bundle/'inference_31b_mtp4_attention_worker.py').exists()
    for key,value in list(spec.items()):
        if key.endswith('_module') and Path(value).parent == old_bundle: spec[key] = str(bundle/Path(value).name)
    driver = PERF/'inference_adk_31b_mtp4_pairs_native.py'
    spec.update(prepared=str(prepared),campaign_driver=str(driver),campaign_driver_sha256=sha(driver))
    spec['overrides']['port'] = 20773
    with socket.socket() as probe: probe.bind(('127.0.0.1',20773))
    spec['contract'] = ('Replacement for externally interrupted startup: prior container killed by orderly '
        'host shutdown/Docker service stop at09:00:46UTC; no public/actor window started. Current '
        'Docker active after new09:30boot, same pinnedimage/Alexrw; no NVMe/EXT4 errors in incident '
        'window. Preserve interruptedrun and all rawjournals; no system/service changes here. '
        'One native12/120s decode-pair performance diagnostic after reusing exact closed26/cross6 '
        'numerical controls. First trial produces126actual2x5 batches; all original8public/18 '
        'token/text/finish/top5/5e-4 repeats and6retained references pass. It then fails the old '
        'runtime observer singleton assertion. Originalexit1/missingafterruntime/powertail remain '
        'failed; independently recovered numerical evidence is not full run closure or speed proof. '
        'Do not replay controls or copy old responses/timestamps into this new run. Exact scheduler/'
        'worker/image/model/flags/cache inputs unchanged. Fresh original8public/repeat/nativeMTP '
        'proof/cacheA130/loaded60layerplacement/nativeKVpool/standardverifier are mandatory before '
        'current actors; original numerical thresholds unchanged. Reuse current paired native '
        'Scheduler/asynccallbacks/eligibility/atmost5nativeemptysteps/singleton1Kprefills/max2 '
        'already-prefilledMTPrequests≤5queries/2Kcompilebuffers/14336KVreserve/12slots/V2/seven '
        'batches/TP1PP6DP1/partition12,12,8,9,7,12/.8VRAM/nativeGPUfeedback/QAT/BF16/cast1/'
        'otherflags0/standard4draft/officialassistant/localPP1/embeddingalias/ownhead/KVdonors/'
        'APCoff/originalattentionandMarlin. No new arithmetic/precision/kernel body. CPU real '
        'allocator/asynccallbacks finish identical64-token ledgers for6/12requests and mixed8K '
        'prefill;6requests create45positivebatches over90nativesteps,12create90over96steps. '
        'These are not timings. Paired6 fixture underfills PP versus12, so its raw27.27s replay '
        'does not establish native12 speed; current bounded measurement must decide. Three new '
        'CPUcontroller guards reject missingproof/failedfreshcanary and restorebindings. '
        'Original129canonicaltask/order/oneassignment/12actorlanes/sampling/tools/long16384cap/'
        '32Kcombined/120sfixedwindow unchanged. Record accepted usefulMFUbounds/prefill/output/'
        'draftacceptance/sixboardpower/energy/DRAM/PCIe/wholecold/actualrunning/batchcounts; '
        'require actual2x5native batches and freshafterruntime/cache/counter closure. Native '
        'trajectories dynamic; no matchedgain/fullquality/taskquality/useful32K/600/allten>50 '
        'promotion. Wholecold excludes the separately retained validation run and is not '
        'an equivalent-wholejob gain comparison. Expected250-350s/800souterbound/660scounters/'
        '22CPU195GiBhost/Docker16CPU64GiB/exclusive0-5/GPU6excluded/4GiBplanning/16GiBfloor/'
        'residentweights/no downloads/copies/cleanup. Queuechecks admission/completion/failure '
        'and local filesystemcompletionevent only.')
    cache = controller.base.mtp.base.base.policy.base.contract(spec)
    sys.path.insert(0,str(prepared)); loader = importlib.util.spec_from_file_location('MTP4_pairs_native_launch_CPU',prepared/'benchmark.py')
    benchmark = importlib.util.module_from_spec(loader); loader.loader.exec_module(benchmark)
    controller.pairs.configure(benchmark,spec,cache); benchmark.IMAGE = spec['image']
    config = benchmark.normalize(json.loads((prepared/'run-config.json').read_text())|spec['overrides'],prepared)
    private = prepared/'CPU_PRIVATE'; private.mkdir(exist_ok=True)
    command = benchmark.docker_command(config,prepared,private,'CPU_NO_ENGINE'); extra = config['vllm_extra_args']
    assert extra[extra.index('--scheduler-cls')+1] == controller.pairs.SCHEDULER
    assert extra[extra.index('--worker-extension-cls')+1] == controller.base.EXTENSION
    assert len(json.loads((private/'cache_control_seed.json').read_text())) == 130
    assert extra[extra.index('--max-num-seqs')+1] == '12' and extra[extra.index('--max-num-scheduled-tokens')+1] == '1024'
    cpu = HERE/'MTP4_pairs_native_launch_CPU_v2.json'
    save(cpu,dict(passed=True,CPU_tests=3,command=command,model_startups=0,GPU_devices=0,
        retained_numerical_proof=str(numerical),native12_CPU_proof=str(proof_path)))
    path = HERE/'MTP4_pairs_native_spec_v2.json'; save(path,spec)
    sources = set(map(Path,old_job['source_sha256'])) | {driver,path,cpu,numerical,proof_path,Path(__file__).resolve(),
        PERF/'test_inference_adk_31b_mtp4_pairs_native.py',HERE/'recover_MTP4_decode_pairs_numerics.py',HERE/'audit_MTP4_pairs_native.py',
        HERE/'MTP4_pairs_native_shutdown_interruption_v1.json'}
    job = dict(old_job,label='adk-31b-MTP4-pairs-native-20261019-v2',timeout_seconds=800,
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(PERF/'inference_adk_admitted_campaign.py'),
            '--spec',str(path),'--output','{output}'],source_sha256={str(p):sha(p) for p in sorted(sources)},decision=spec['contract'])
    validate(job); manifest = HERE/'MTP4_pairs_native_job_v2.json'; save(manifest,job)
    if admit:
        state = json.loads(subprocess.check_output([sys.executable,str(PERF/'gpu_queue.py'),'status'],text=True))
        assert not state['paused'] and not state['sensing_error'] and not state['orphaned_jobs']
        assert shutil.disk_usage('/alex/gemma_swe_artifacts').free >= 16*2**30
        save(HERE/'MTP4_pairs_native_queue_admission_v2.json',state)
        subprocess.run([sys.executable,str(PERF/'gpu_queue.py'),'enqueue',str(manifest)],check=True)
    print(json.dumps(dict(prepared=True,admitted=admit,fresh_public_responses=8,reused_exact_frozen_responses=18,native_seconds=120)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--admit',action='store_true')
    prepare(parser.parse_args().admit)
