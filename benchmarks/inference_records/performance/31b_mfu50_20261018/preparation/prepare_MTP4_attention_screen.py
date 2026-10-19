"""Freeze a bounded numerical model gate after both actual-input operation screens."""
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
import inference_adk_31b_mtp4_attention_screen as controller


def prepare(admit):
    operation = HERE/'actual_attention_operation_closed_audit_v2.json'
    assert json.loads(operation.read_text())['actual_input_operation_screen_qualified']
    proof_path = HERE/'MTP4_attention_installed_CPU_v2.json'
    proof = json.loads(proof_path.read_text()); assert proof['returncode'] == 0
    for source,digest in proof['source_sha256'].items(): assert sha(Path(source)) == digest
    checked = json.loads(proof['stdout'].strip().splitlines()[-1])
    assert checked['passed'] and checked['scratch_rejections'] == 4 and checked['native_fallback_cases'] == 11
    backend_path = HERE/'MTP4_attention_native_backend_fix_CPU_v2.json'
    backend = json.loads(backend_path.read_text()); assert backend['returncode'] == 0
    assert json.loads(backend['stdout'].strip().splitlines()[-1])['route'] == 'selected'
    for source,digest in backend['source_sha256'].items(): assert sha(Path(source)) == digest
    old_job = json.loads((HERE/'MTP4_decode_profile_job_v1.json').read_text())
    for source,digest in old_job['source_sha256'].items(): assert sha(Path(source)) == digest
    spec = json.loads((HERE/'MTP4_decode_profile_spec_v1.json').read_text())
    prepared = Path('/alex/gemma_swe_artifacts/31b_mfu50_20261018/MTP4_attention_screen_v2')
    prepared.mkdir(exist_ok=True)
    for name,digest in spec['prepared_sources_sha256'].items():
        source = Path(spec['prepared'])/name; assert sha(source) == digest; copy(source,prepared/name)
    old_bundle = Path(spec['scheduler_module']).parent
    bundle = prepared/'scheduler_bundle'; bundle.mkdir(exist_ok=True)
    for source in old_bundle.glob('*.py'): copy(source,bundle/source.name)
    for name in ('inference_31b_mtp4_attention_worker.py','inference_31b_query5_segments.py','inference_adk_qat_prefill_reuse.py'):
        copy(PERF/name,bundle/name)
    for key,value in list(spec.items()):
        if key.endswith('_module') and Path(value).parent == old_bundle: spec[key] = str(bundle/Path(value).name)
    for key in ('nsys_root','nsys_launcher_sha256'): spec.pop(key,None)
    driver = PERF/'inference_adk_31b_mtp4_attention_screen.py'
    spec.update(prepared=str(prepared),campaign_driver=str(driver),campaign_driver_sha256=sha(driver))
    spec['overrides']['port'] = 20770
    with socket.socket() as probe: probe.bind(('127.0.0.1',20770))
    decision = ('One original bounded26reply plus6retained MTP4 numerical screen. Native q5 '
        'global attention is~1.1ms/layer/255regs in closed trace; E2BM32 transfer rejected '
        '2.44xslower atsingleton31Bgeometry. Separate native16segment/M16 host candidate '
        'passes all10 actual31B BF16/FP64 cases on5090 and4090 with nativeinterleaved '
        'KVstrides and nativeBF16 KVscaleviews,near32K graph6.34x/5.65x '
        'operation gain; bytes differ, no whole-model gain/quality implication. Preserve '
        'current QAT/BF16/castpreserve1/otherflags0/standardMTP4/officialassistant/localPP1/'
        'TP1PP6DP1/partition12,12,8,9,7,12/.8VRAM/12slots/2Kbuffers/native1Kdispatch/'
        '14336KVreservation/APCoff/V2/sevenslots/waitingfirst/nativeGPUfeedback/cacheA130. '
        'First model screen passes8/18/cross6 but witnessselected0 onallranks,so it '
        'earns no candidatequality/performance qualification. Actualinstalledbackend '
        'CPUforward reproduces originalselector rejection: BF16 autoKV stillpasses '
        'expandedK/Vscaleviews. Correctselector requires BF16/KVQuantMode.NONE and '
        'passes these originalviews unchanged. Actualnativebackend CPUfixture now '
        'selectscandidate; no additionalmodelstart used toidentifythiscause. '
        'Only customop attention host dispatch for singletonmaxq5/global512/32Q4KV/'
        'page32/BF16/causal/quantNONE: nativeM16/kernel bodies/16FP32segments/32keytile. '
        'Allother paths delegate original; insufficient native FP32 scratch fails before '
        'launch. No length-dependent CPUguard that freezes wrong choice into captured '
        'CUDAgraph. Installed CPU realimport/sourceguards,11fallback objectidentity, '
        '4scratchcapacity/precision/threshold rejections,original/candidate exceptions '
        'andBF16 inputbytes pass;3controller regressions verify extension-only swap, '
        'firstnumericalfailure stop andcontroller restoration. Actualfrozen Docker '
        'normalization/cacheA130 proof before enqueue. Original8public/repeat and18 '
        'serial/concurrent6/serial realSWEhistories natural2048/greedy42/top5/5e-4/'
        'token/text/finish/cache0/preempt0 and6retained crossconfig comparisons bind. '
        'Stopfirstfailure,retainpartialoutputs/sources/choices; no tolerance relaxation. '
        'No nativeactors/profiling/fullquality/nativeSWEtaskquality/600/allten>50/default '
        'promotion. CollectoriginalMFU/usefulprefill/generation/power/energy/DRAM/PCIe '
        'andwholecold fromsameexistingobservers; hostlaunchcountsnotgraphreplays. '
        'Expected200-350s/1000squeuebound/original660scounters,22CPU195GiBhost/'
        'Docker16CPU64GiB/exclusive0-5/GPU6excluded,4GiBplanning/16GiBfreefloor, '
        'residentweights/no downloads/copies/cleanup. Queuechecks only admission/'
        'completion/failure,localfilesystemcompletionevent.')
    spec['contract'] = decision
    cache = controller.base.mtp.base.base.policy.base.contract(spec)
    sys.path.insert(0,str(prepared))
    loader = importlib.util.spec_from_file_location('MTP4_attention_launch_CPU',prepared/'benchmark.py')
    benchmark = importlib.util.module_from_spec(loader); loader.loader.exec_module(benchmark)
    controller.configure(benchmark,spec,cache); benchmark.IMAGE = spec['image']
    config = benchmark.normalize(json.loads((prepared/'run-config.json').read_text())|spec['overrides'],prepared)
    private = prepared/'CPU_PRIVATE'; private.mkdir(exist_ok=True)
    command = benchmark.docker_command(config,prepared,private,'CPU_NO_ENGINE')
    extra = config['vllm_extra_args']
    assert extra[extra.index('--max-num-seqs')+1] == '12'
    assert extra[extra.index('--max-num-batched-tokens')+1] == '2048'
    assert extra[extra.index('--max-num-scheduled-tokens')+1] == '1024'
    assert extra[extra.index('--worker-extension-cls')+1] == controller.EXTENSION
    assert '--profiler-config' not in extra and '/nsys/bin/nsys' not in command
    assert 'CUDA_VISIBLE_DEVICES='+','.join(spec['serving_gpu_uuids']) in command
    assert len(json.loads((private/'cache_control_seed.json').read_text())) == 130
    cpu = HERE/'MTP4_attention_screen_launch_CPU_v2.json'
    save(cpu,dict(passed=True,CPU_tests=3,GPU_devices=0,model_startups=0,command=command,
        installed_dispatcher_proof=str(proof_path),original_26_and_cross6_gates_preserved=True))
    path = HERE/'MTP4_attention_screen_spec_v2.json'; save(path,spec)
    sources = set(map(Path,old_job['source_sha256'])) | {driver,path,cpu,operation,proof_path,
        Path(__file__).resolve(),HERE/'probe_MTP4_attention_CPU.py',HERE/'audit_MTP4_attention_screen.py',backend_path,
        HERE/'probe_attention_native_backend_CPU.py',
        HERE/'MTP4_attention_canary_audit.py',PERF/'test_inference_adk_31b_mtp4_attention_screen.py',
        PERF/'inference_31b_mtp4_attention_worker.py',PERF/'inference_31b_query5_segments.py',
        PERF/'inference_adk_qat_prefill_reuse.py'}
    job = dict(old_job,label='adk-31b-MTP4-attention-screen-20261019-v2',timeout_seconds=1000,
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(PERF/'inference_adk_admitted_campaign.py'),
            '--spec',str(path),'--output','{output}'],source_sha256={str(p):sha(p) for p in sorted(sources)},decision=decision)
    validate(job); manifest = HERE/'MTP4_attention_screen_job_v2.json'; save(manifest,job)
    if admit:
        state = json.loads(subprocess.check_output([sys.executable,str(PERF/'gpu_queue.py'),'status'],text=True))
        assert not state['paused'] and not state['sensing_error'] and not state['orphaned_jobs']
        assert shutil.disk_usage('/alex/gemma_swe_artifacts').free >= 16*2**30
        save(HERE/'MTP4_attention_screen_queue_admission_v2.json',state)
        subprocess.run([sys.executable,str(PERF/'gpu_queue.py'),'enqueue',str(manifest)],check=True)
    print(json.dumps(dict(prepared=True,admitted=admit,CPU_tests=3,public_responses=8,frozen_responses=18,cross_comparisons=6)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--admit',action='store_true')
    prepare(parser.parse_args().admit)
