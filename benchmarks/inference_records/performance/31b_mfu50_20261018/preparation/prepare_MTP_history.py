"""Prepare one three-cold-engine long-history MTP numerical gate."""
import argparse
import ast
from datetime import datetime,timezone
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
import inference_adk_31b_mtp_history as controller


def prepare(admit):
    proof=HERE/'MTP_local_bootstrap_closed_audit_v1.json'
    assert json.loads(proof.read_text())['initialization_and_native_MTP_proof_qualified']
    spec=json.loads((HERE/'MTP_local_bootstrap_spec_v1.json').read_text())
    prepared=Path('/alex/gemma_swe_artifacts/31b_mfu50_20261018/MTP_history_v1');prepared.mkdir(exist_ok=True)
    for name,digest in spec['prepared_sources_sha256'].items():
        source=Path(spec['prepared'])/name;assert sha(source)==digest;copy(source,prepared/name)
    bundle=prepared/'scheduler_bundle';bundle.mkdir(exist_ok=True)
    for source in Path(spec['scheduler_module']).parent.glob('*.py'):copy(source,bundle/source.name)
    for key in ('scheduler_module','partition_witness_module','budget_scheduler_module','policy_witness_module'):
        spec[key]=str(bundle/Path(spec[key]).name)
    for name in ('inference_31b_mtp_history_budget.py','inference_31b_mtp_history_worker.py'):copy(PERF/name,bundle/name)
    driver=PERF/'inference_adk_31b_mtp_history.py'
    spec.update(prepared=str(prepared),campaign_driver=str(driver),campaign_driver_sha256=sha(driver),
        history_bundle_sha256={p.name:sha(p) for p in sorted(bundle.glob('*.py'))})
    spec['history_ports']=dict(zip(controller.PHASES,(20734,20735,20736)))
    spec['overrides']['port']=20734
    for port in spec['history_ports'].values():
        with socket.socket() as probe:probe.bind(('127.0.0.1',port))
    assert 'compile_cache' not in spec
    prompts=controller.mtp.base.histories(spec)
    scope=(
        'Final acceptance is unchanged native agent/SWE including long replies and useful near32K work, '
        '>50% usefulBF16/FP32-reference MFU600s/all10minutes, original quality and equivalent-quality coldjobtime/energy. '
        'Private one-token MTP now initializes on PP6 and passes8 smallmath repeats; those do not establish native '
        'counterfactual long-history numerics, speed or quality. Need this cheaper gate before fullcorpus/nativeactors. '
        'Prior v2 completed its nativecontrol373/1283tokens, then failed beforeMTPstartup on reused-port EADDRINUSE; retain zero candidate responses and original exit1. New v3 declares distinct20734/20735/20736 ports and checks actual phase specs/commands before dispatch. Three fresh engines nativebefore/MTP/nativeafter, original retained SWE sessions0/4 firstturns, '
        '4101/25585 prompttokens, natural2048 cap, greedy42/top5 and frozen5e-4 token/text/finish/probability gates. '
        'No min_tokens/ignore_eos/padding/referencecontinuation or generated replies fed into retained turns. '
        'All6maximum responses/12288generatedtokens; serialHTTP only, no candidate retries/reselection. '
        'Stop candidate on first difference and retainbytes; nativeafter remains a prospective cold-start control '
        'to distinguish control drift. API/startup failure stops the job. Passing requires all6, exact controls '
        'and original frozen gates, plus at leastone naturalMTP reply>=512tokens. '
        'Same original31BQAT/BF16activations/BF16KV/32K/TP1PP6DP1/.8VRAM/maxseq6/APCoff/V2/seven slots, '
        'fixed contiguous layerpartition12,12,8,9,7,12 and canonicalUUIDs. '
        'Same native AsyncScheduler subclass in all3engines; enginecapacity2048/effectivetokenbudget1024 only. '
        'Old BudgetScheduler forbids speculation; new class calls unchanged nativeAsync and restorescapacity onerrors, '
        'without changing request admission, sampled-token feedback or verifier. Actualsingleton/1K/nativeorMTP steps logged. '
        'Candidate uses previously checked localdraftPP1/targetPP6 config, nativeembeddingalias, official pinned QAT '
        'assistant, originalownhead, correct58/58/58/59 KVdonors and unchanged standardverifier. '
        'Actual nativebefore/after runtime must have no speculativeconfig/speculator; MTPactual proposals and verification '
        'required afterreset. Actual policy/placement/UUIDownership and rawpreemptions0/cache0 checked. '
        'Fifteen newCPU regressions cover capacity restoration/overflow/native failure, actual screen first probability '
        'difference, preemptions, graceful child cleanup on timeout/SIGTERM and actual observer cleanup. Exact-image worker imports and frozen launch commands '
        'for all3phases checked withoutGPU. Separate coldcaches/no cacheseeding, original source/image/defaults untouched. '
        'Capture allphase postready boardenergy/DRAM/PCIe and serverprefill/decode counters plus parent coldmodel '
        'boardenergy throughcleanup. Short screen only: no nativeactor/taskquality/full1501/sustainedMFU qualification. '
        'Expected500-800s from original373/1283 natural replies and roughly120s coldstartup each; '
        '350s eachchild/1200s queuehardbound,22CPU195GiBhost/Docker16CPU64GiB,exclusiveGPUs0-5/GPU6excluded. '
        'FIFO preserves livequality and priority owners, no hardware/image/service changes or automatic successor.')
    spec['contract']=scope
    commands={};cache=controller.mtp.base.policy.base.contract(spec);sys.path.insert(0,str(prepared))
    for phase in controller.PHASES:
        loader=importlib.util.spec_from_file_location('MTP_history_CPU_'+phase,prepared/'benchmark.py')
        benchmark=importlib.util.module_from_spec(loader);loader.loader.exec_module(benchmark)
        settings=controller.phase_spec(spec,phase);controller.configure(benchmark,settings,cache,phase);benchmark.IMAGE=spec['image']
        config=benchmark.normalize(json.loads((prepared/'run-config.json').read_text())|settings['overrides'],prepared)
        private=prepared/('CPU_PRIVATE_'+phase);private.mkdir(exist_ok=True)
        command=benchmark.docker_command(config,prepared,private,'CPU_NO_ENGINE');commands[phase]=command
        assert config['port']==spec['history_ports'][phase]
        extra=config['vllm_extra_args'];assert extra[extra.index('--scheduler-cls')+1]==controller.SCHEDULER
        extension=extra[extra.index('--worker-extension-cls')+1]
        assert extension==(controller.local.EXTENSION if phase=='MTP' else 'inference_31b_mtp_history_worker.NativeHistoryWorker')
        assert ('--speculative-config' in extra)==(phase=='MTP')
        if phase=='MTP':
            assert json.loads(extra[extra.index('--speculative-config')+1])==dict(method='mtp',model='/assistant',num_speculative_tokens=1,quantization=None,rejection_sample_method='standard')
            assert 'type=bind,src='+spec['assistant_directory']+',dst=/assistant,readonly' in command
        assert config['context_length']==32768 and config['pipeline_parallel']==6 and config['tensor_parallel']==1
        assert 'CUDA_VISIBLE_DEVICES='+','.join(spec['serving_gpu_uuids']) in command
        for key,value in controller.mtp.base.policy.POLICY.items():assert command.count(key+'='+value)==1
    code=('import json;from inference_31b_mtp_history_budget import HistoryBudgetScheduler; '
        'from inference_31b_mtp_history_worker import NativeHistoryWorker; '
        'from inference_31b_mtp_local_worker import LocalMtpWorkerExtension; '
        'from vllm.v1.core.sched.async_scheduler import AsyncScheduler; '
        'assert issubclass(HistoryBudgetScheduler,AsyncScheduler); '
        'assert callable(NativeHistoryWorker.gemma31b_history_witness); '
        'print(json.dumps(dict(installed_workers_scheduler_import_passed=True,CPU_only=True,GPU_devices=0)))')
    cmd=['docker','run','--rm','--network','none','--read-only','--cpus','1','--memory','2g','--tmpfs','/tmp:rw,size=128m',
        '-e','NVIDIA_VISIBLE_DEVICES=void','-e','CUDA_VISIBLE_DEVICES=','-e','PYTHONPATH=/code','-e','XDG_CACHE_HOME=/tmp/cache',
        '--mount','type=bind,src='+str(bundle)+',dst=/code,readonly','--entrypoint','/usr/bin/python3',spec['image_id'],'-B','-c',code]
    imported_path=HERE/'MTP_history_installed_CPU_v1.json'
    if not imported_path.exists():
        imported=subprocess.run(cmd,capture_output=True,text=True,timeout=45)
        save(imported_path,dict(returncode=imported.returncode,command=cmd,stdout=imported.stdout,stderr=imported.stderr,
            bundle_sha256=spec['history_bundle_sha256']))
    imported=json.loads(imported_path.read_text());assert imported['returncode']==0 and imported['bundle_sha256']==spec['history_bundle_sha256']
    cpu=HERE/'MTP_history_CPU_v3.json';save(cpu,dict(passed=True,new_CPU_regressions=15,exact_image_worker_imports_passed=True,
        frozen_launch_commands=commands,prompt_tokens=[len(prompts[i]) for i in controller.SESSIONS],model_startups=0,GPU_devices=0))
    path=HERE/'MTP_history_spec_v3.json';save(path,spec);sources=set()
    pending=[driver,PERF/'inference_adk_admitted_campaign.py',PERF/'inference_31b_mtp_history_budget.py',
        PERF/'inference_31b_mtp_history_worker.py',PERF/'inference_31b_mtp_local_worker.py']
    while pending:
        source=pending.pop()
        if source in sources:continue
        sources.add(source)
        for node in ast.walk(ast.parse(source.read_text())):
            modules=[a.name for a in node.names] if isinstance(node,ast.Import) else [node.module] if isinstance(node,ast.ImportFrom) and node.module else []
            for module in modules:
                dependency=PERF/(module.split('.')[0]+'.py')
                if dependency.exists():pending.append(dependency)
    sources.update((path,cpu,proof,imported_path,Path(__file__).resolve(),PERF/'gpu_queue.py',
        PERF/'test_inference_31b_mtp_history_budget.py',PERF/'test_inference_adk_31b_mtp_history.py',ROOT/'benchmarks/gpu_setup/run.py'))
    job=dict(label='adk-31b-MTP-natural-history-20261018-v3',kind='performance',gpus=list(range(6)),cpu_threads=22,worker_threads=1,
        max_ram_gib=195,timeout_seconds=1200,command=[str(ROOT/'benchmarks/.venv/bin/python'),str(PERF/'inference_adk_admitted_campaign.py'),
            '--spec',str(path),'--output','{output}'],source_sha256={str(p):sha(p) for p in sorted(sources)},decision=scope)
    validate(job);manifest=HERE/'MTP_history_job_v3.json';save(manifest,job)
    save(HERE/'MTP_history_admission_decision_v3.json',dict(CPU_passed=True,hard_bound_seconds=1200,
        maximum_generated_tokens=12288,model_quality_qualified=False,job_sha256=sha(manifest),decision=scope))
    if admit:
        state=json.loads(subprocess.check_output([sys.executable,str(PERF/'gpu_queue.py'),'status'],text=True))
        age=(datetime.now(timezone.utc)-datetime.fromisoformat(state['utc'])).total_seconds()
        assert -2<=age<=30 and not state['paused'] and not state['sensing_error'] and not state['orphaned_jobs']
        assert 'gpu_queue.py' in Path('/proc',str(state['daemon_pid']),'cmdline').read_bytes().decode()
        assert job['label'] not in state['running']+state['pending'] and shutil.disk_usage(prepared).free>50*2**30
        assert 'rw' in subprocess.check_output(['findmnt','-no','OPTIONS','/alex'],text=True).strip().split(',')
        available=int(next(l.split()[1] for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')))*1024
        assert available>30*2**30
        for label in state['running']:
            launch=json.loads((ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/label/'launch.json').read_text());assert Path('/proc',str(launch['pid'])).exists()
        save(HERE/'MTP_history_queue_admission_v3.json',dict(utc=datetime.now(timezone.utc).isoformat(),state=state,
            mem_available_bytes=available,Alex_free_bytes=shutil.disk_usage(prepared).free,existing_owners_preserved=True))
        subprocess.run([sys.executable,str(PERF/'gpu_queue.py'),'enqueue',str(manifest)],check=True)
    print(json.dumps(dict(prepared=True,admitted=admit,label=job['label'])))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--admit',action='store_true');prepare(parser.parse_args().admit)
