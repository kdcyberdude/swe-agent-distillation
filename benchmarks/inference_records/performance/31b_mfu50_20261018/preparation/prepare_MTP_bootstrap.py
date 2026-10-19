"""Freeze one guarded native31B PP6 MTP compatibility proof after CPU checks."""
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
import inference_adk_31b_mtp_bootstrap as controller


def prepare(admit):
    spec=json.loads((HERE/'cast_budget_spec_v1.json').read_text());receipt=HERE/'MTP_QAT_assistant_download_receipt_v1.json'
    snapshot=json.loads(receipt.read_text());assert snapshot['completed'] and snapshot['effective_token_ID_mapping_exact']
    for name in ('MTP_native_embedding_guards_CPU_v1.json','MTP_native_embedding_installed_CPU_v1.json'):
        result=json.loads((HERE/name).read_text());assert result['returncode']==0
    for name,digest in json.loads((HERE/'MTP_native_embedding_guards_CPU_v1.json').read_text())['source_sha256'].items():
        assert sha(Path(name))==digest
    prepared=Path('/alex/gemma_swe_artifacts/31b_mfu50_20261018/MTP_bootstrap_v1');prepared.mkdir(exist_ok=True)
    for name,digest in spec['prepared_sources_sha256'].items():
        source=Path(spec['prepared'])/name;assert sha(source)==digest;copy(source,prepared/name)
    bundle=prepared/'scheduler_bundle';bundle.mkdir(exist_ok=True)
    for key in ('scheduler_module','partition_witness_module','budget_scheduler_module','policy_witness_module'):
        source=Path(spec[key]);target=bundle/source.name;copy(source,target);spec[key]=str(target)
    for name in ('inference_31b_policy_witness.py','inference_adk_qat_attention_probe.py','inference_31b_mtp_embedding.py','inference_31b_mtp_worker.py'):
        copy(PERF/name,bundle/name)
    driver=PERF/'inference_adk_31b_mtp_bootstrap.py'
    spec.update(prepared=str(prepared),campaign_driver=str(driver),campaign_driver_sha256=sha(driver),
        assistant_directory=snapshot['directory'],assistant_receipt=str(receipt),assistant_receipt_sha256=sha(receipt))
    spec['overrides']['port']=20458
    with socket.socket() as probe:probe.bind(('127.0.0.1',20458))
    spec['contract']=(
        'Final acceptance remains native agent/SWE including long replies, usefulMFU>50% over600s/all10minutes withoutqualityloss. '
        'This is one bounded PRIVATE initialization/public-repeat MTP proof, not a serving promotion or performance benchmark. '
        'Original official31BQATcompressed-tensors target/BF16activation+KV/TP1PP6DP1/canonical0-5/'
        'partition12,12,8,9,7,12/.8/maxseq6/context32768/chunk2048/APCoff/V2/async/greedy42 unchanged. '
        'Use untouched nativeAsyncScheduler because the existing custom singleton scheduler explicitly prohibits speculation. '
        'One drafttoken, methodmtp, standard native rejection verifier, verified public QAT-q4_0-unquantized assistant '
        'snapshot96d4c8ca3cb38c107a8478587878124895d1e844, BF16draftstorage/no draftquantization. '
        'QAT precision pairing is NOT established by static metadata and will not be claimed from this small proof. '
        'Public snapshot971265641bytes upstreamGit/LFShash+readback verified; exact effective target vocabulary/IDs. '
        'NativePP1 embedding sharing is restricted by aPP==1 condition. Private hook may share the EXISTING resident '
        'native VocabParallelEmbedding module on rank5 only, after exact fullvocabulary/backbone/dtype/layout/device/'
        'TP1PP6DP1/QAT guards; preserve assistant1024-wide head. No new embedding storage or lookup arithmetic. '
        'If the real last-stage embedding is missing, fail rather than substitute another tensor. '
        'Native proposer and standard verifier bodies are pinned unchanged; wrappers count successful actual calls only. '
        'Before/after six-rank policy/placement/owners; onlylast-rank Gemma4Speculator, target local58/full59 KV donors, '
        'actual sharing and standard verification. Reset startup counters before requests; require positive actual '
        'native proposal/verification calls. Six exact-image CPU alias/layout/meta-tensor guards, installed import '
        'and11controller CPU cases pass including firstloss/repeat/cache rejection plus native observer cleanup. '
        'Four originalcorrect math cases85/408/340/831, twice, originalprompttokens/natural512cap/greedy42/top5. '
        'Stop at first originalcorrect loss or repeat token/text/finish/top5/logprob5e-4 mismatch; no retry, forcedoutput, '
        'answers/reference continuations in prompts or tolerance relaxation. Max8responses/4096generatedtokens. '
        'All prompts are short: changing effective1K to native2K capacity does not pad or extend their original inputs. '
        'Record postready power/DRAM/PCIe and raw native spec metrics; no usefulMFU, whole-job efficiency or general '
        'quality claim. The source and GPUstate of existing jobs are preserved; no image/firmware/power changes. '
        'Expected300-500s including target+draft coldstart and8natural math responses;800s queuehardbound, '
        '22CPU195GiBhost/Docker16CPU64GiB,exclusiveGPUs0-5/GPU6excluded. FIFO behind live and queued jobs. '
        'No automatic successor. A pass only permits later numerical/quality/performance tests of this candidate.')
    cache=controller.base.policy.base.contract(spec);sys.path.insert(0,str(prepared))
    loader=importlib.util.spec_from_file_location('MTP_bootstrap_CPU',prepared/'benchmark.py');benchmark=importlib.util.module_from_spec(loader);loader.loader.exec_module(benchmark)
    controller.configure(benchmark,spec,cache);benchmark.IMAGE=spec['image']
    config=benchmark.normalize(json.loads((prepared/'run-config.json').read_text())|spec['overrides'],prepared)
    private=prepared/'CPU_PRIVATE';private.mkdir(exist_ok=True);command=benchmark.docker_command(config,prepared,private,'CPU_NO_ENGINE')
    args=config['vllm_extra_args'];assert '--scheduler-cls' not in args
    assert args[args.index('--worker-extension-cls')+1]==controller.EXTENSION
    assert json.loads(args[args.index('--speculative-config')+1])==dict(method='mtp',model='/assistant',num_speculative_tokens=1,
        quantization=None,rejection_sample_method='standard')
    assert 'type=bind,src='+snapshot['directory']+',dst=/assistant,readonly' in command
    assert 'CUDA_VISIBLE_DEVICES='+','.join(spec['serving_gpu_uuids']) in command and str(bundle)+':/request_pipeline:ro' in command
    for key,value in controller.base.policy.POLICY.items():assert command.count(key+'='+value)==1
    assert subprocess.check_output(['docker','image','inspect','-f','{{.Id}}',spec['image']],text=True).strip()==spec['image_id']
    cpu=HERE/'MTP_bootstrap_CPU_v1.json';save(cpu,dict(passed=True,controller_CPU_cases=11,exact_image_alias_guard_cases=6,
        installed_native_source_checks=True,actual_frozen_launch_checked=True,command=command,model_startups=0,GPU_devices=0,
        source_sha256={str(p):sha(p) for p in (driver,PERF/'test_inference_adk_31b_mtp_bootstrap.py')}))
    path=HERE/'MTP_bootstrap_spec_v1.json';save(path,spec)
    sources=set();pending=[driver,PERF/'inference_adk_admitted_campaign.py',PERF/'inference_31b_mtp_worker.py']
    while pending:
        source=pending.pop()
        if source in sources:continue
        sources.add(source)
        for node in ast.walk(ast.parse(source.read_text())):
            modules=[a.name for a in node.names] if isinstance(node,ast.Import) else [node.module] if isinstance(node,ast.ImportFrom) and node.module else []
            for module in modules:
                dep=PERF/(module.split('.')[0]+'.py')
                if dep.exists():pending.append(dep)
    sources.update((path,cpu,receipt,Path(__file__).resolve(),PERF/'test_inference_adk_31b_mtp_bootstrap.py',
        PERF/'test_inference_31b_mtp_embedding.py',HERE/'MTP_native_embedding_guards_CPU_v1.json',HERE/'MTP_native_embedding_installed_CPU_v1.json',
        HERE/'MTP_QAT_assistant_download_plan_v1.json',HERE/'download_MTP_QAT_assistant.py',PERF/'gpu_queue.py',ROOT/'benchmarks/gpu_setup/run.py'))
    job=dict(label='adk-31b-MTP-bootstrap-20261018-v1',kind='performance',gpus=list(range(6)),cpu_threads=22,worker_threads=1,
        max_ram_gib=195,timeout_seconds=800,command=[str(ROOT/'benchmarks/.venv/bin/python'),str(PERF/'inference_adk_admitted_campaign.py'),
            '--spec',str(path),'--output','{output}'],source_sha256={str(p):sha(p) for p in sorted(sources)},decision=spec['contract'])
    validate(job);manifest=HERE/'MTP_bootstrap_job_v1.json';save(manifest,job)
    save(HERE/'MTP_bootstrap_admission_decision_v1.json',dict(CPU_passed=True,initialization_only_candidate=True,
        hard_bound_seconds=800,maximum_generated_tokens=4096,GPU_quality_qualified=False,job_sha256=sha(manifest),decision=spec['contract']))
    if admit:
        state=json.loads(subprocess.check_output([sys.executable,str(PERF/'gpu_queue.py'),'status'],text=True))
        age=(datetime.now(timezone.utc)-datetime.fromisoformat(state['utc'])).total_seconds()
        assert -2<=age<=30 and not state['paused'] and not state['sensing_error'] and not state['orphaned_jobs']
        assert 'gpu_queue.py' in Path(f'/proc/{state["daemon_pid"]}/cmdline').read_bytes().decode()
        assert job['label'] not in state['running']+state['pending']
        assert shutil.disk_usage(prepared).free>50*2**30
        assert 'rw' in subprocess.check_output(['findmnt','-no','OPTIONS','/alex'],text=True).strip().split(',')
        available=int(next(l.split()[1] for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')))*1024;assert available>30*2**30
        save(HERE/'MTP_bootstrap_queue_admission_v1.json',dict(utc=datetime.now(timezone.utc).isoformat(),state=state,
            mem_available_bytes=available,Alex_free_bytes=shutil.disk_usage(prepared).free,existing_owners_preserved=True))
        subprocess.run([sys.executable,str(PERF/'gpu_queue.py'),'enqueue',str(manifest)],check=True)
    print(json.dumps(dict(prepared=True,admitted=admit,label=job['label'])))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--admit',action='store_true');prepare(parser.parse_args().admit)
