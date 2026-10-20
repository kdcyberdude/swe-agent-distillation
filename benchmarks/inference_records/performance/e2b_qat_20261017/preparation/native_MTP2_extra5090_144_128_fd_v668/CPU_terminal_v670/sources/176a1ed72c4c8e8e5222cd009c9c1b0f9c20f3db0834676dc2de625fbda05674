"""Freeze one additional5090 native MTP2 offer screen."""
import ast
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import shutil
import signal
import socket
import statistics
import sys
import types
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[5]
BASE=Path(__file__).resolve().parents[1]
PRIOR=BASE/'preparation/native_MTP2_P32768_CG640_mem97_wm3_fd_v502_cache'
PREP=BASE/'preparation/native_MTP2_extra5090_144_128_fd_v668'
RUNTIME=Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/prepared_native_MTP2_extra5090_144_128_fd_v668')
BATCHES=[144,144,128,128,128,144]


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def write(path,value):
    with path.open('x') as stream:stream.write(json.dumps(value,indent=2)+'\n')


if __name__=='__main__':
    os.sched_setaffinity(0,{max(os.sched_getaffinity(0))})
    os.sched_setscheduler(0,os.SCHED_IDLE,os.sched_param(0))
    resource.setrlimit(resource.RLIMIT_AS,(1536*2**20,1536*2**20))
    signal.alarm(120)
    sys.path.insert(0,str(ROOT/'benchmarks/training_perf'))
    from gpu_queue import validate
    from inference_adk_qat_fd_run import admit
    from inference_adk_qat_mtp_adk import validate_inputs
    from inference_adk_qat_mtp2_fd_adk import validate_joint,native_entry_tree
    old_spec,old_job=read(PRIOR/'run_spec.json'),read(PRIOR/'job.json')
    closed=read(PRIOR/'closed_audit_v502_cache.json')
    assert closed['valid_short_screen'] and not any(closed['campaign_preemptions_by_rank'].values())
    assert read(PRIOR/'per_gpu_work_v502_cache.json')['passed']
    assert all(sha(Path(path))==digest for path,digest in old_job['source_sha256'].items())
    assert old_spec['batch_size_per_gpu']==128 and sum(BATCHES)==816
    assert not old_spec.get('kernel_profile')
    run=Path(closed['run']);record=Path(old_spec['records'])/run.name
    hardware=read(record/'hardware_artifact_manifest.json')
    inputs=[run/'performance/window.json',run/'performance/server_metrics.jsonl']
    for path in inputs:
        assert sha(path)==hardware[str(path)]['sha256'] and path.stat().st_size==hardware[str(path)]['bytes']
    window=read(inputs[0]);samples=[]
    with inputs[1].open() as stream:
        for line in stream:
            row=json.loads(line)
            if (window['start_monotonic']<=row['before']['monotonic_ns']/1e9
                    and row['after']['monotonic_ns']/1e9<=window['end_monotonic']):samples.append(row)
    observations=[]
    for rank in range(6):
        row=dict(rank=rank,proposed_lanes=BATCHES[rank])
        for name in ('num_requests_running','num_requests_waiting','kv_cache_usage_perc'):
            values=[]
            for sample in samples:
                found=[value for key,value in sample['metrics'].items()
                    if key.startswith('vllm:'+name+'{')
                    and re.search(r'(?:\{|,)engine="'+str(rank)+r'"(?:,|})',key)]
                assert len(found)==1 and found[0]>=0
                values.extend(found)
            row[name]=dict(count=len(values),mean=statistics.mean(values),median=statistics.median(values),
                min=min(values),max=max(values),zero_fraction=values.count(0)/len(values))
        observations.append(row)
    PREP.mkdir();RUNTIME.mkdir();prepared=RUNTIME/'prepared';prepared.mkdir()
    for name,digest in old_spec['prepared_sources_sha256'].items():
        source=PRIOR/'prepared_sources'/name
        assert sha(source)==digest
        target=prepared/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
    original=read(prepared/'run-config.json');config=deepcopy(original)
    flags=config['vllm_extra_args'];position=flags.index('--max-num-seqs')+1
    assert flags[position]=='128';flags[position]='144'
    assert flags[flags.index('--max-num-batched-tokens')+1]=='32768'
    assert flags[flags.index('--watermark')+1]=='0.03' and config['gpu_memory_utilization']==.97
    assert json.loads(flags[flags.index('--speculative-config')+1])==dict(
        method='mtp',model='/assistant',num_speculative_tokens=2,quantization=None,rejection_sample_method='standard')
    initial=BASE/'preparation/host_supply_restored_v476/compaction_state_initial.json'
    assert sha(initial)=='6a31192a3e606dafe7b3808143f81dda788091b1f159ec414392771f997b61ed'
    state=RUNTIME/'compaction_state';state.mkdir();shutil.copyfile(initial,state/'state.json')
    config.update(port=22548,compaction_state_dir=str(state))
    inverse=deepcopy(config);inverse['vllm_extra_args'][position]='128'
    inverse.update({key:original[key] for key in ('port','compaction_state_dir')})
    assert inverse==original
    (prepared/'run-config.json').write_text(json.dumps(config,indent=2)+'\n')
    hashes={name:sha(prepared/name) for name in old_spec['prepared_sources_sha256']}
    assert {name for name in hashes if hashes[name]!=old_spec['prepared_sources_sha256'][name]}=={'run-config.json'}
    spec=deepcopy(old_spec)
    spec.update(prepared=str(prepared),prepared_sources_sha256=hashes,batch_size_per_gpu=144,
        batch_sizes_per_gpu=BATCHES,records=str(BASE/'runs_native_MTP2_extra5090_144_128_fd_v668'))
    validate_inputs(spec,draft_tokens=2);validate_joint(spec)
    native_entry_tree(spec['shared_git_entry_source_sha256'])
    descriptors=admit(spec)
    assert descriptors['actor_lanes']==816 and descriptors['descriptor_demand_bound']==2704
    fake=types.ModuleType('adk_submission');fake.VllmConfig=lambda **kwargs:kwargs
    class Server:
        def __init__(self,config,**kwargs):self.config=config
        def build_cmd(self):return ['/usr/bin/python3','-m','vllm.entrypoints.openai.api_server']
    fake.VllmServer=Server;fake.discover_adapters=lambda *args,**kwargs:types.SimpleNamespace(adapters={})
    swe=types.ModuleType('swegemma.config');swe.ALLOWED_ADAPTER_EXTENSIONS=()
    node=next(node for node in ast.parse((prepared/'runtime.py').read_text()).body
        if isinstance(node,ast.FunctionDef) and node.name=='server_objects')
    namespace=dict(SUBMISSION=Path('/submission'))
    exec(compile(ast.Module(body=[node],type_ignores=[]),'<actual-frozen-server-binding>','exec'),namespace)
    with patch.dict(sys.modules,{'adk_submission':fake,'swegemma.config':swe}):
        old_server,_=namespace['server_objects'](original);new_server,_=namespace['server_objects'](config)
    bound=deepcopy(new_server.config)
    native_position=bound['extra_args'].index('--max-num-seqs')+1
    assert bound['extra_args'][native_position]=='144'
    bound['extra_args'][native_position]='128'
    if 'port' in bound:bound['port']=old_server.config['port']
    assert bound==old_server.config
    controller=ROOT/'benchmarks/training_perf/inference_adk_qat_run.py'
    run_node=next(node for node in ast.parse(controller.read_text()).body if isinstance(node,ast.FunctionDef) and node.name=='run')
    begin=next(i for i,node in enumerate(run_node.body) if isinstance(node,ast.Assign)
        and any(isinstance(target,ast.Name) and target.id=='batch' for target in node.targets))
    end=next(i for i,node in enumerate(run_node.body) if isinstance(node,ast.Assign)
        and any(isinstance(target,ast.Name) and target.id=='model' for target in node.targets))
    guards=ast.Module(body=deepcopy(run_node.body[begin:end]),type_ignores=[])
    checked=dict(spec=spec,config=config)
    exec(compile(guards,'<actual-native-batch-admission>','exec'),checked)
    assert checked['batches']==BATCHES
    invalid=deepcopy(spec);invalid['batch_sizes_per_gpu'][0]=145
    try:exec(compile(guards,'<actual-native-invalid-batch>','exec'),dict(spec=invalid,config=config))
    except ValueError:pass
    else:raise AssertionError('Original native batch bound must reject145')
    probes=[]
    try:
        for port in range(22548,22554):
            probe=socket.socket();probe.bind(('127.0.0.1',port));probes.append(probe)
    finally:
        for probe in probes:probe.close()
    assert shutil.disk_usage(RUNTIME).free>=64*2**30
    policy=('Native MTP2/QAT/BF16/standard verifier/TP1/PP1/DP6/API6,32K context and unchanged graph640, '
        'P32768,.97 memory,watermark.03,M32/local2D/q5 helpers and exact14K initial state. '
        'Only native maximum sequences128->144 and per-replica actor lanes128each->144,144,128,128,128,144 '
        'plus fresh namespaces/ports change. Total816 lanes, FD4096, setup16/26CPU/200GiB Docker remain. '
        'No weights, precision, sampling/stopping/caps, task IDs, verifier, arithmetic or numerical/quality guard change. '
        'APC must be enabled on all six actual engine readbacks; hits excluded from useful executed FLOPs.')
    decision=('The valid uniform128control has44.0-45.5%lower MFU on5090ranks and52.7-55.7%on4090ranks '
        'with different work/cache mixes. The fixed-total144/112trial is slower, so retain every4090at128actor '
        'lanes and add16lanes per5090. Global demand rises768->816; this is not a fixed-work speed comparison. '
        'Original99scrapes show5090KV usage50-60% with little waiting, while4090s are near93-96%. '
        'CPU23.08average cores inside a26CPUquota and original200GiBcontainer/208GiBqueue bounds motivate '
        'one bounded offer test; extra actor RSS/reclaim/CPU pressure or cache reuse can offset gains. '
        'No linear concurrency-to-MFU forecast, per-rank pool inference, quality tolerance or global budget change.')
    limits=('One exclusiveGPUs0-5 performance screen,26CPU/208GiBqueue/200GiBDocker/1800swhole,480warmup/120measured. '
        'Keep native startup capacity guard,64/16GiB disk,zero full-campaign preemptions/context/task errors, '
        'source/witness/seed/FD/work conservation and complete attempt retention. GPU6 excluded. '
        'Track same-window MFU, uncached and completed-call prefill/generation,power/energy,DRAM/PCIe and APC hits. '
        'Task frequency/cache history can differ by rank; no task-quality, equivalent-work speedup,600s/alltenwindows '
        'or uniformfull32K qualification from this screen.')
    spec['user_policy']=policy+decision+limits
    write(PREP/'run_spec.json',spec);write(PREP/'contract.json',dict(policy=policy,decision=decision,cost_and_limits=limits))
    write(PREP/'offered_load_diagnosis.json',dict(passed=True,interior_scrapes=len(samples),per_rank=observations,
        input_sha256={str(path):sha(path) for path in inputs},original_closed_audit_sha256=sha(PRIOR/'closed_audit_v502_cache.json'),
        inference='Different observed resource/work mixes motivate one bounded allocation trial; no causal architecture or speed estimate.'))
    write(PREP/'CPU_preparation.json',dict(passed=True,configuration_exact_inverse=True,
        frozen_server_binding_forwarding_passed=True,original_native_batch_guards_executed=True,
        invalid_batch145_rejected=True,descriptor_admission=descriptors,global_actor_lanes=816,per_rank_actor_lanes=BATCHES,
        unchanged_executable_helper_files=len(hashes)-1,initial_state_sha256=sha(initial),
        compilation_config=read(PRIOR/'CPU_preparation.json')['compilation_config'],
        scope='CPU1/1536MiB/120s. Actual frozen binding with external ADK constructor mocked; original native '
              'MTP2 input/joint/caller, batch and descriptor guards. No model/GPU or performance/quality claim.'))
    shutil.copytree(prepared,PREP/'prepared_sources')
    (PREP/'.gitignore').write_text('# Exact small frozen actor source archive.\n!prepared_sources/submission.zip\n')
    (PREP/'README.md').write_text('# Additional5090 native concurrency screen\n\n'+decision+'\n\n'+policy+'\n\n'+limits+'\n')
    sources=[Path(__file__),BASE/'preparation/prepare_native_MTP2_extra5090_v668.py',
        ROOT/'benchmarks/training_perf/inference_adk_qat_extra5090_load_audit.py',
        ROOT/'benchmarks/training_perf/test_inference_adk_qat_extra5090_load_audit.py',PRIOR/'closed_audit_v502_cache.json',PRIOR/'per_gpu_work_v502_cache.json',
        BASE/'preparation/prefix_cache_tracking_v616/contract_and_CPU_evidence.json',
        ROOT/'benchmarks/training_perf/inference_adk_prefix_cache_readout.py',
        ROOT/'benchmarks/training_perf/test_inference_adk_prefix_cache_readout.py',
        *[path for path in PREP.rglob('*') if path.is_file()]]
    job=deepcopy(old_job)
    job.update(label='adk-e2b-qat-MTP2-extra5090-144-128-P32768-CG640-mem97-wm3-20261020-v668',
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(ROOT/'benchmarks/training_perf/inference_adk_qat_mtp2_fd_adk.py'),
            '--spec',str(PREP/'run_spec.json'),'--output','{output}'],
        source_sha256={**old_job['source_sha256'],**{str(path):sha(path) for path in sources}},
        decision=decision+policy+limits)
    validate(job);write(PREP/'job.json',job)
    print(json.dumps(dict(prepared=True,CPU_binding_passed=True,global_lanes=sum(BATCHES),source_pins=len(job['source_sha256']),GPU_enqueued=False)))
