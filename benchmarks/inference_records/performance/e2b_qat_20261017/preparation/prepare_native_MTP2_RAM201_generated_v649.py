"""Freeze one memory-limit-only screen of the current uniform native MTP2 control."""
import ast
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import signal
import socket
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[4]
BASE=HERE.parent
PRIOR=HERE/'native_MTP2_P32768_CG640_mem97_wm3_fd_v502_cache'
NAME='native_MTP2_P32768_CG640_mem97_wm3_RAM201_fd_v649'
PREP=HERE/NAME
RUNTIME=Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017')/('prepared_'+NAME)


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def write(path,value):
    with path.open('x') as stream:stream.write(json.dumps(value,indent=2)+'\n')


if __name__=='__main__':
    os.sched_setaffinity(0,{max(os.sched_getaffinity(0))})
    os.sched_setscheduler(0,os.SCHED_IDLE,os.sched_param(0))
    resource.setrlimit(resource.RLIMIT_AS,(1536*2**20,1536*2**20));signal.alarm(120)
    sys.path.insert(0,str(ROOT/'benchmarks/training_perf'))
    from gpu_queue import validate
    from inference_adk_qat_mtp_adk import validate_inputs
    from inference_adk_qat_mtp2_fd_adk import validate_joint,native_entry_tree
    from inference_adk_qat_fd_run import admit
    old_spec,old_job=read(PRIOR/'run_spec.json'),read(PRIOR/'job.json')
    closed=read(PRIOR/'closed_audit_v502_cache.json')
    diagnosis=read(HERE/'current_MTP2_host_pressure_v644/readout.json')
    assert closed['valid_short_screen'] and diagnosis['passed']
    assert diagnosis['original_memory_max_events_delta']==403
    assert not any(closed['campaign_preemptions_by_rank'].values())
    assert not closed['full_campaign_context_failures'] and not closed['metrics']['campaign_task_errors']
    assert (old_job['cpu_threads'],old_job['max_ram_gib'])==(26,208)
    assert not old_spec.get('kernel_profile') and old_spec['batch_size_per_gpu']==128
    for path,digest in old_job['source_sha256'].items():assert sha(path)==digest,path
    PREP.mkdir();RUNTIME.mkdir();prepared=RUNTIME/'prepared';prepared.mkdir()
    for name,digest in old_spec['prepared_sources_sha256'].items():
        source=PRIOR/'prepared_sources'/name;assert sha(source)==digest
        target=prepared/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
    original=read(prepared/'run-config.json');config=deepcopy(original)
    assert config['memory_gib']==200 and config['cpu_threads']==26 and config.get('actor_nice',0)==0
    initial=HERE/'host_supply_restored_v476/compaction_state_initial.json'
    assert sha(initial)=='6a31192a3e606dafe7b3808143f81dda788091b1f159ec414392771f997b61ed'
    state=RUNTIME/'compaction_state';state.mkdir();shutil.copyfile(initial,state/'state.json')
    config.update(memory_gib=201,port=22542,compaction_state_dir=str(state))
    inverse=deepcopy(config);inverse.update({key:original[key] for key in ('memory_gib','port','compaction_state_dir')})
    assert inverse==original
    (prepared/'run-config.json').write_text(json.dumps(config,indent=2)+'\n')
    hashes={name:sha(prepared/name) for name in old_spec['prepared_sources_sha256']}
    assert {name for name in hashes if hashes[name]!=old_spec['prepared_sources_sha256'][name]}=={'run-config.json'}
    spec=deepcopy(old_spec);spec.update(prepared=str(prepared),prepared_sources_sha256=hashes,
        records=str(BASE/('runs_'+NAME)))
    validate_inputs(spec,draft_tokens=2);validate_joint(spec);native_entry_tree(spec['shared_git_entry_source_sha256'])
    descriptors=admit(spec);assert descriptors['actor_lanes']==768
    assert descriptors['descriptor_demand_bound']==2560
    source=prepared/'benchmark.py'
    function=next(node for node in ast.parse(source.read_text()).body
                  if isinstance(node,ast.FunctionDef) and node.name=='docker_command')
    namespace=dict(Path=Path,IMAGE=old_spec['image'])
    exec(compile(ast.Module(body=[function],type_ignores=[]),'<exact-frozen-Docker-memory-forwarding>','exec'),namespace)
    command=namespace['docker_command'](config,Path('/frozen'),Path('/owned-run'),'CPU-fixture-only')
    assert command[command.index('--memory')+1]=='201g' and command[command.index('--cpus')+1]=='26'
    assert command[command.index('--gpus')+1]=='"device=0,1,2,3,4,5"'
    previous=namespace['docker_command'](inverse,Path('/frozen'),Path('/owned-run'),'CPU-fixture-only')
    assert previous==namespace['docker_command'](original,Path('/frozen'),Path('/owned-run'),'CPU-fixture-only')
    probes=[]
    try:
        for port in range(22542,22548):
            probe=socket.socket();probe.bind(('127.0.0.1',port));probes.append(probe)
    finally:
        for probe in probes:probe.close()
    assert shutil.disk_usage(RUNTIME).free>=64*2**30
    policy=('Only Docker host memory200->201GiB and fresh port/state/output namespaces differ from '
        'the exact native MTP2 uniform128 control. All34 executable/helper files, QAT/BF16/standard '
        'verifier,32K ceiling, graph640,P32768,.97KV,watermark.03,M32/local2D/q5, native scheduler, '
        'sampling/stopping/task/initial14Kstate and APC remain. FD4096/setup16/26CPU/global768 lanes. '
        'Actor nice0 and affinity unchanged. Retain original numerical and no-lower-score quality gates.')
    decision=('Current best48.6593-48.9479% remains below50. Same-window host evidence shows403memory.max '
        'events,6,041,438direct page reclaims,130.45GiB mean anon and54.70GiB file memory,23.08average '
        'CPU cores and no quota throttling. Test one modest memory relief within the existing208GiB '
        'reservation;7GiB remains outside Docker. PSI memory full0.359% alone does not establish '
        'recoverable time. Extra cache capacity may help, have no effect or change trajectories/APC. '
        'No predicted MFU, causal speedup, resource-budget expansion or automatic follow-up.')
    limits=('One exclusiveGPUs0-5 screen,26CPU/208GiBqueue/201GiBDocker/1800swhole,480warmup/120measured. '
        'GPU6/other services excluded. Preserve source/seed/witness/initial-load/native-capacity/64-16GiB '
        'disk/zero full-campaign preemption-context-task-error and complete attempt retention gates. '
        'Track same-window useful MFU, prefill/generation, power/energy, DRAM/PCIe and APC token hits; '
        'cached tokens excluded from executed FLOPs. No600s/all-ten-minute, uniformfull32K, ADK '
        'accuracy or equivalent-quality whole-job promotion from this screen.')
    spec['user_policy']=policy+decision+limits
    write(PREP/'run_spec.json',spec);write(PREP/'contract.json',dict(policy=policy,decision=decision,cost_and_limits=limits))
    write(PREP/'CPU_preparation.json',dict(passed=True,configuration_exact_inverse=True,
        unchanged_executable_helper_files=len(hashes)-1,descriptor_admission=descriptors,
        actual_frozen_Docker_memory_forwarding=True,Docker_execution_mocked=True,
        frozen_Docker_argv=command,queue_reservation_GiB=208,container_limit_GiB=201,
        outside_container_margin_GiB=7,initial_state_sha256=sha(initial),
        compilation_config=read(PRIOR/'CPU_preparation.json')['compilation_config']))
    shutil.copytree(prepared,PREP/'prepared_sources')
    (PREP/'.gitignore').write_text('# Exact frozen actor source archive.\n!prepared_sources/submission.zip\n')
    (PREP/'README.md').write_text('# Current native MTP2 host memory screen\n\n'+decision+'\n\n'+policy+'\n\n'+limits+'\n')
    sources=[Path(__file__),HERE/'current_MTP2_host_pressure_v644/readout.json',
        HERE/'diagnose_current_host_pressure_v644.py',HERE/'prepare_native_MTP2_RAM201_v649.py',
        HERE/'fork_client_footprint_v648/readout.json',HERE/'probe_fork_client_footprint_v648.py',
        *list(PREP.rglob('*'))]
    pins={str(path):sha(path) for path in sources if path.is_file()}
    job=deepcopy(old_job);job.update(label='adk-e2b-qat-MTP2-hostRAM201-P32768-CG640-mem97-wm3-20261020-v649',
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(ROOT/'benchmarks/training_perf/inference_adk_qat_mtp2_fd_adk.py'),
                 '--spec',str(PREP/'run_spec.json'),'--output','{output}'],
        source_sha256={**old_job['source_sha256'],**pins},decision=policy+decision+limits)
    validate(job);write(PREP/'job.json',job)
    print(json.dumps(dict(prepared=True,source_pins=len(job['source_sha256']),container_memory_GiB=201,
                         unchanged_queue_reservation_GiB=208,GPU_enqueued=False)))
