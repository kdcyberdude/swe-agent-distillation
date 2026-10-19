"""Freeze and admit the exact long-history gate after the native batch canary."""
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
import inference_adk_31b_cast_mixed_history as controller


def prepare(admit):
    spec=json.loads((HERE/'natural_pipeline_spec_v1.json').read_text())
    proof=HERE/'cast_batch_canary_closed_audit_v1.json';audit=json.loads(proof.read_text())
    assert audit['short_batch_canary_qualified'] and audit['completed_responses']==30
    assert not audit['native_correct_candidate_incorrect'] and not audit['repeat_mismatches']
    for name,digest in audit['source_sha256'].items():assert sha(Path(name))==digest
    prepared=Path('/alex/gemma_swe_artifacts/31b_mfu50_20261018/cast_mixed_history_v1');prepared.mkdir(exist_ok=True)
    for name,digest in spec['prepared_sources_sha256'].items():
        source=Path(spec['prepared'])/name;assert sha(source)==digest;copy(source,prepared/name)
    bundle=prepared/'scheduler_bundle';bundle.mkdir(exist_ok=True)
    for key in ('scheduler_module','partition_witness_module','budget_scheduler_module','policy_witness_module','isolated_budget_module'):
        source=Path(spec[key]);target=bundle/source.name;copy(source,target);spec[key]=str(target)
    for name in ('inference_31b_policy_witness.py','inference_adk_qat_attention_probe.py'):copy(PERF/name,bundle/name)
    driver=PERF/'inference_adk_31b_cast_mixed_history.py'
    spec.update(prepared=str(prepared),campaign_driver=str(driver),campaign_driver_sha256=sha(driver),
        cast_batch_canary=str(proof),cast_batch_canary_sha256=sha(proof))
    spec['overrides']['port']=20456
    with socket.socket() as probe:probe.bind(('127.0.0.1',20456))
    spec['contract']=(
        'Native agent/SWE including long replies remains final acceptance. Bounded same-engine native serial/mixed6/serial '
        'gate on the original six first-turn real SWE histories,4101..26698 prompttokens and natural2048 cap/greedy42. '
        '18responses,max36864generatedtokens; unchanged token/text/finish/top5/logprob5e-4/cache0/preempt0 gates. '
        'No forced minimum, ignoreEOS, padding, reference continuation or preferred-response retry. '
        'Six independent HTTP requests only in candidate; nativeAsyncScheduler may combine eligible real requests. '
        'Actual multi-request batches required in candidate, singleton serial controls required before/after. '
        'Same originalQAT/BF16activation+KV/TP1PP6DP1/canonical0-5/partition12,12,8,9,7,12/.8/maxseq6/'
        '2048capacity/effective1K/APCoff/V2/seven slots/cast-preservation1/otherinvarianceflags0. '
        'The independently closed30-reply public/repeat canary passed with up to4requests in actual model batches; '
        'this does not establish numerical identity on long histories, full1501 quality or any speedup. '
        'Seven CPU cases cover natural stopping/concurrent dispatch/unchanged frozen gates, missing mixed work, '
        'three native observer cleanup calls and restoration of private-process helper bindings on success/error. '
        'Reuses tested original cold sampler/observer/readout through process-local callbacks, restored in finally; '
        'all shared source files and imported live workers remain untouched. '
        'Actual policy/placement/worker mapping before/after, every scheduler step,1100s collectors and separate '
        'whole cold-model energy retained. Raw full-phase metrics remain diagnostic until independent frozen audit. '
        'Stop before successor phase at first frozen/cache/preemption failure; all already dispatched responses finish. '
        '980s postready phase-admission deadline;1300s whole queue bound,22CPU195GiBhost/Docker16CPU64GiB. '
        'GPUs0-5 exclusive/GPU6excluded. Expected350-550s including cold start; original isolated equivalent400.4s. '
        'No profile or model arithmetic/kernel change. Existing isolated recipe measured11.36..18.98% bounds in '
        'a120s native tool-loop screen with actual prompts1.7K..11.2K, not warmed32K or600s qualification. '
        'This test checks whether weight reuse is numerically viable before another native run. '
        'Original serial1501/all1458 no-loss sweep and prior failures remain intact. No automatic successor or promotion.')
    cache=controller.base.policy.base.contract(spec);prompts=controller.base.histories(spec)
    sys.path.insert(0,str(prepared));loader=importlib.util.spec_from_file_location('cast_mixed_CPU',prepared/'benchmark.py')
    benchmark=importlib.util.module_from_spec(loader);loader.loader.exec_module(benchmark)
    controller.configure(benchmark,spec,cache);benchmark.IMAGE=spec['image']
    config=benchmark.normalize(json.loads((prepared/'run-config.json').read_text())|spec['overrides'],prepared)
    private=prepared/'CPU_PRIVATE';private.mkdir(exist_ok=True);command=benchmark.docker_command(config,prepared,private,'CPU_NO_ENGINE')
    assert config['vllm_extra_args']==spec['overrides']['vllm_extra_args']+[
        '--scheduler-cls','inference_31b_prefill_budget.BudgetScheduler','--worker-extension-cls',controller.base.policy.EXTENSION]
    assert 'CUDA_VISIBLE_DEVICES='+','.join(spec['serving_gpu_uuids']) in command and str(bundle)+':/request_pipeline:ro' in command
    for key,value in controller.base.policy.POLICY.items():assert command.count(key+'='+value)==1
    assert subprocess.check_output(['docker','image','inspect','-f','{{.Id}}',spec['image']],text=True).strip()==spec['image_id']
    cpu=HERE/'cast_mixed_history_CPU_v1.json';save(cpu,dict(passed=True,CPU_regressions=7,actual_frozen_launch_checked=True,
        prompt_lengths=list(map(len,prompts)),command=command,GPU_devices=0,model_startups=0,
        source_sha256={str(p):sha(p) for p in (driver,PERF/'test_inference_adk_31b_cast_mixed_history.py')}))
    path=HERE/'cast_mixed_history_spec_v1.json';save(path,spec)
    sources=set();pending=[driver,PERF/'inference_adk_admitted_campaign.py']
    while pending:
        source=pending.pop()
        if source in sources:continue
        sources.add(source)
        for node in ast.walk(ast.parse(source.read_text())):
            modules=[a.name for a in node.names] if isinstance(node,ast.Import) else [node.module] if isinstance(node,ast.ImportFrom) and node.module else []
            for module in modules:
                dep=PERF/(module.split('.')[0]+'.py')
                if dep.exists():pending.append(dep)
    sources.update((path,cpu,proof,Path(__file__).resolve(),PERF/'test_inference_adk_31b_cast_mixed_history.py',
        PERF/'gpu_queue.py',ROOT/'benchmarks/gpu_setup/run.py',HERE/'native_SWE_long_reply_acceptance_v1.json'))
    job=dict(label='adk-31b-cast-mixed-history-20261018-v1',kind='performance',gpus=list(range(6)),
        cpu_threads=22,worker_threads=1,max_ram_gib=195,timeout_seconds=1300,
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(PERF/'inference_adk_admitted_campaign.py'),'--spec',str(path),'--output','{output}'],
        source_sha256={str(p):sha(p) for p in sorted(sources)},decision=spec['contract'])
    validate(job);manifest=HERE/'cast_mixed_history_job_v1.json';save(manifest,job)
    save(HERE/'cast_mixed_history_admission_decision_v1.json',dict(CPU_passed=True,hard_bound_seconds=1300,
        canary_qualified=True,numerical_gate_pending=True,job_sha256=sha(manifest),decision=spec['contract']))
    if admit:
        state=json.loads(subprocess.check_output([sys.executable,str(PERF/'gpu_queue.py'),'status'],text=True))
        age=(datetime.now(timezone.utc)-datetime.fromisoformat(state['utc'])).total_seconds()
        assert -2<=age<=30 and not state['paused'] and not state['sensing_error'] and not state['orphaned_jobs']
        assert 'gpu_queue.py' in Path(f'/proc/{state["daemon_pid"]}/cmdline').read_bytes().decode()
        assert job['label'] not in state['running']+state['pending']
        assert shutil.disk_usage(prepared).free>50*2**30
        assert 'rw' in subprocess.check_output(['findmnt','-no','OPTIONS','/alex'],text=True).strip().split(',')
        available=int(next(l.split()[1] for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')))*1024
        assert available>30*2**30
        save(HERE/'cast_mixed_history_queue_admission_v1.json',dict(utc=datetime.now(timezone.utc).isoformat(),state=state,
            mem_available_bytes=available,Alex_free_bytes=shutil.disk_usage(prepared).free,existing_owners_preserved=True))
        subprocess.run([sys.executable,str(PERF/'gpu_queue.py'),'enqueue',str(manifest)],check=True)
    print(json.dumps(dict(prepared=True,admitted=admit,label=job['label'])))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--admit',action='store_true');prepare(parser.parse_args().admit)
