"""Admit one local-assistant initialization proof after the reproduced PP error."""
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
from types import SimpleNamespace

from prepare_partition import ROOT,HERE,PERF,sha,save
from prepare_policy_prefix import copy
from gpu_queue import validate
import inference_adk_31b_mtp_local_bootstrap as controller


def prepare(admit):
    spec=json.loads((HERE/'MTP_bootstrap_spec_v1.json').read_text())
    root=HERE/'MTP_PP6_startup_root_cause_v1.json';assert json.loads(root.read_text())['root_cause_identified_for_this_startup_failure']
    configproof=HERE/'MTP_local_draft_config_installed_CPU_v2.json';result=json.loads(configproof.read_text());assert result['returncode']==0
    assert json.loads(result['stdout'].strip().splitlines()[-1])['full_native_config_validation_passed']
    for name,digest in result['source_sha256'].items():assert sha(Path(name))==digest
    prepared=Path('/alex/gemma_swe_artifacts/31b_mfu50_20261018/MTP_local_bootstrap_v1');prepared.mkdir(exist_ok=True)
    for name,digest in spec['prepared_sources_sha256'].items():
        source=Path(spec['prepared'])/name;assert sha(source)==digest;copy(source,prepared/name)
    bundle=prepared/'scheduler_bundle';bundle.mkdir(exist_ok=True)
    for source in Path(spec['scheduler_module']).parent.glob('*.py'):copy(source,bundle/source.name)
    for key in ('scheduler_module','partition_witness_module','budget_scheduler_module','policy_witness_module'):
        spec[key]=str(bundle/Path(spec[key]).name)
    for name in ('inference_31b_mtp_local_config.py','inference_31b_mtp_local_worker.py'):copy(PERF/name,bundle/name)
    driver=PERF/'inference_adk_31b_mtp_local_bootstrap.py'
    spec.update(prepared=str(prepared),campaign_driver=str(driver),campaign_driver_sha256=sha(driver),
        local_config_CPU=str(configproof),local_config_CPU_sha256=sha(configproof),startup_root_cause=str(root),startup_root_cause_sha256=sha(root))
    spec['overrides']['port']=20462
    with socket.socket() as probe:probe.bind(('127.0.0.1',20462))
    spec['contract']=(
        'Final acceptance stays native agent/SWE including long replies, usefulMFU>50% over600s/all10minutes, noqualityloss. '
        'Prior private MTP attempt failed before readiness/zeroresponses: native draft config inherited PP6, while '
        'Gemma4MTPModel does not implement SupportsPP. Installed actual ModelConfig/registry reproduces the error. '
        'Native complete VllmConfig constructors pass when only draft parallel_config is copied withPP1; target '
        'PP6/QAT/BF16 and forced TRITON_ATTN remain. CPU usesdeviceCPU metadata and createszero global groups/modeltensors; '
        'it does not prove GPU execution. First CPU setup omitted required is_encoder_decoder; failedbytes/source '
        'retained, correctedfrom originaldecoder-onlyschema. No native validation bypass or false SupportsPP marker. '
        'One separate bounded PRIVATE startup/public-repeat proof, same official31BtargetQAT/assistantQAT snapshot, '
        'TP1PP6DP1/canonical0-5/partition12,12,8,9,7,12/.8/maxseq6/32K/2Kcapacity/APCoff/V2/nativeAsyncScheduler/'
        'cast-preservation1/otherinvarianceflags0/one-draft/standardverifier unchanged. '
        'Only actual finalPP rank may create copied localdraftconfigPP1. Actual target/globalPP6 remains required '
        'before/after, with native target embedding alias and original1024-wide assistant head, no weight copy. '
        'Native proposer/verifier bodies sourcepinned unchanged. Original local58/full59 KV donors and successful '
        'actual native calls afterreset required. New read-only witness checks localdraft1, target/global6, TP1DP1 '
        'and forcedbackend, with no drafter on earlier ranks.13targetedCPU cases pass; previous11public/repeat/'
        'cleanup and6embedding guards unchanged. Actual installedworker import and actual runcallback/frozen '
        'normalizer/Docker boundary checked onCPU, no modelstartup. '
        'Four originalcorrect GSM85/408/340/831 twice, originalprompts/natural512cap/greedy42/top5. '
        'Unchanged public/no-new-loss, repeat token/text/finish/top5/logprob5e-4, cache0/preempt0 gates. '
        'Stop at first loss/unstable repeat and retain partialoutputs; no response retries or preferred selection. '
        'Prior GPU failure generatedzero responses and remains failed. No logits, prompts, caps, weights or precision '
        'change. Max8responses/4096generatedtokens. Postready power/DRAM/PCIe/rawspecmetrics retained; no MFU/speed/'
        'wholejobenergy/fullQATpairing/1501/native taskquality claim. '
        'Expected300-500s,800shardqueuebound,22CPU195GiBhost/Docker16CPU64GiB,exclusive0-5/GPU6excluded. '
        'FIFO preserves all owners and live quality sources. No defaultimage/service/hardware change or automatic successor.')
    code=('import json; import inference_31b_mtp_local_worker as w; '
        'assert w.base.Gemma4Speculator._create_draft_vllm_config is w.create; '
        'assert issubclass(w.LocalMtpWorkerExtension,w.base.MtpWorkerExtension); '
        'print(json.dumps(dict(installed_private_worker_import_passed=True,CPU_only=True,GPU_devices=0)))')
    command=['docker','run','--rm','--network','none','--read-only','--cpus','1','--memory','2g','--tmpfs','/tmp:rw,size=256m',
        '--env','NVIDIA_VISIBLE_DEVICES=void','--env','CUDA_VISIBLE_DEVICES=','--env','OMP_NUM_THREADS=1',
        '--env','PYTHONPATH=/code','--env','XDG_CACHE_HOME=/tmp/cache',
        '--mount','type=bind,src='+str(bundle)+',dst=/code,readonly','--entrypoint','/usr/bin/python3',spec['image_id'],'-B','-c',code]
    imported_path=HERE/'MTP_local_worker_installed_CPU_v1.json'
    if not imported_path.exists():
        imported=subprocess.run(command,capture_output=True,text=True,timeout=45)
        save(imported_path,dict(returncode=imported.returncode,command=command,stdout=imported.stdout,stderr=imported.stderr,
            source_sha256={str(PERF/name):sha(PERF/name) for name in ('inference_31b_mtp_local_config.py','inference_31b_mtp_local_worker.py')}))
    imported=json.loads(imported_path.read_text());assert imported['returncode']==0 and imported['command']==command
    for name,digest in imported['source_sha256'].items():assert sha(Path(name))==digest
    sys.path.insert(0,str(prepared));loader=importlib.util.spec_from_file_location('MTP_local_actual_CPU',prepared/'benchmark.py')
    benchmark=importlib.util.module_from_spec(loader);loader.loader.exec_module(benchmark);checked={}
    class Boundary(Exception):pass
    def boundary(args,settings,configure):
        configure(benchmark);benchmark.IMAGE=settings['image']
        config=benchmark.normalize(json.loads((prepared/'run-config.json').read_text())|settings['overrides'],prepared)
        private=prepared/'CPU_PRIVATE';private.mkdir(exist_ok=True);command=benchmark.docker_command(config,prepared,private,'CPU_NO_ENGINE')
        extra=config['vllm_extra_args'];assert '--scheduler-cls' not in extra
        assert extra[extra.index('--worker-extension-cls')+1]==controller.EXTENSION
        assert json.loads(extra[extra.index('--speculative-config')+1])==dict(method='mtp',model='/assistant',num_speculative_tokens=1,quantization=None,rejection_sample_method='standard')
        assert 'CUDA_VISIBLE_DEVICES='+','.join(spec['serving_gpu_uuids']) in command
        assert 'type=bind,src='+spec['assistant_directory']+',dst=/assistant,readonly' in command
        for key,value in controller.base.base.policy.POLICY.items():assert command.count(key+'='+value)==1
        checked.update(actual_run_callback_checked=True,actual_frozen_launch_checked=True,command=command,model_startups=0,GPU_devices=0)
        raise Boundary
    native=controller.base.native.run;controller.base.native.run=boundary
    try:
        try:controller.run(SimpleNamespace(output=prepared/'CPU_NOT_CREATED'),spec)
        except Boundary:pass
        else:raise ValueError('CPU run did not reach the actual launch boundary')
    finally:controller.base.native.run=native
    cpu=HERE/'MTP_local_bootstrap_CPU_v1.json';save(cpu,dict(passed=True,targeted_CPU_cases=13,installed_private_worker_import_passed=True,
        full_native_config_constructor_CPU_passed=True,**checked,source_sha256={str(p):sha(p) for p in
            (driver,PERF/'test_inference_31b_mtp_local_config.py',HERE/'MTP_local_worker_installed_CPU_v1.json',configproof)}))
    path=HERE/'MTP_local_bootstrap_spec_v1.json';save(path,spec);sources=set()
    pending=[driver,PERF/'inference_adk_admitted_campaign.py',PERF/'inference_31b_mtp_local_worker.py']
    while pending:
        source=pending.pop()
        if source in sources:continue
        sources.add(source)
        for node in ast.walk(ast.parse(source.read_text())):
            modules=[a.name for a in node.names] if isinstance(node,ast.Import) else [node.module] if isinstance(node,ast.ImportFrom) and node.module else []
            for module in modules:
                dep=PERF/(module.split('.')[0]+'.py')
                if dep.exists():pending.append(dep)
    sources.update((path,cpu,root,configproof,Path(__file__).resolve(),PERF/'test_inference_31b_mtp_local_config.py',
        HERE/'MTP_local_worker_installed_CPU_v1.json',PERF/'gpu_queue.py',ROOT/'benchmarks/gpu_setup/run.py'))
    job=dict(label='adk-31b-MTP-local-bootstrap-20261018-v1',kind='performance',gpus=list(range(6)),cpu_threads=22,worker_threads=1,
        max_ram_gib=195,timeout_seconds=800,command=[str(ROOT/'benchmarks/.venv/bin/python'),str(PERF/'inference_adk_admitted_campaign.py'),
            '--spec',str(path),'--output','{output}'],source_sha256={str(p):sha(p) for p in sorted(sources)},decision=spec['contract'])
    validate(job);manifest=HERE/'MTP_local_bootstrap_job_v1.json';save(manifest,job)
    save(HERE/'MTP_local_bootstrap_admission_decision_v1.json',dict(CPU_passed=True,hard_bound_seconds=800,
        GPU_startup_qualified=False,job_sha256=sha(manifest),decision=spec['contract']))
    if admit:
        state=json.loads(subprocess.check_output([sys.executable,str(PERF/'gpu_queue.py'),'status'],text=True))
        age=(datetime.now(timezone.utc)-datetime.fromisoformat(state['utc'])).total_seconds()
        assert -2<=age<=30 and not state['paused'] and not state['sensing_error'] and not state['orphaned_jobs']
        assert 'gpu_queue.py' in Path(f'/proc/{state["daemon_pid"]}/cmdline').read_bytes().decode()
        assert job['label'] not in state['running']+state['pending'] and shutil.disk_usage(prepared).free>50*2**30
        assert 'rw' in subprocess.check_output(['findmnt','-no','OPTIONS','/alex'],text=True).strip().split(',')
        available=int(next(l.split()[1] for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')))*1024;assert available>30*2**30
        for label in state['running']:
            launch=json.loads((ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/label/'launch.json').read_text());assert Path(f'/proc/{launch["pid"]}').exists()
        save(HERE/'MTP_local_bootstrap_queue_admission_v1.json',dict(utc=datetime.now(timezone.utc).isoformat(),state=state,
            mem_available_bytes=available,Alex_free_bytes=shutil.disk_usage(prepared).free,existing_owners_preserved=True))
        subprocess.run([sys.executable,str(PERF/'gpu_queue.py'),'enqueue',str(manifest)],check=True)
    print(json.dumps(dict(prepared=True,admitted=admit,label=job['label'])))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--admit',action='store_true');prepare(parser.parse_args().admit)
