"""Source-only actual fresh builders and held per-mode diagnostic admissions."""
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import resource
import time

import grpo31_ACTING_observer_profile_service_resume_20261009 as actor
import grpo31_ACTING_observer_profile_controller_resume_20261009 as controller

HERE=Path(__file__).resolve().parent
ROOT=actor.d.ROOT
PREFIX='grpo31-ACTING-observer-profile-'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(name,value):
    path=HERE/(PREFIX+name)
    with path.open('x') as stream:
        json.dump(value,stream,sort_keys=True,indent=2,allow_nan=False);stream.write('\n')
    return path


def main():
    began=time.monotonic()
    if os.sched_getaffinity(0)!={45}:raise ValueError('CPU45 source prep only')
    old_packet=HERE/'grpo31-actor-gpu5-resume-20261008-source-packet-v1.json'
    packet=json.loads(old_packet.read_text())
    sources=dict(packet['source_sha256'])
    added=[Path(__file__),Path(actor.__file__),Path(controller.__file__),
        HERE/'grpo31_ACTING_observer_profile_core_resume_20261009.py',
        HERE/'grpo31_ACTING_observer_profile_ranges_resume_20261009.py',
        HERE/'grpo31-ACTING-observer-profile-site-v2/sitecustomize.py',
        HERE/'grpo31_ACTING_observer_profile_resume_20261009.py',
        HERE/'grpo31-ACTING-observer-profile-preparation-v1.json',
        HERE/'grpo31-ACTING-observer-profile-first-ACTING-original-operand-v1.json',
        HERE/'grpo31-ACTING-observer-profile-prepare-v1.py',
        HERE/'grpo31_base_epoch_remaining_binder_seed5_supervisor_v5_resume_20261008.py']
    bounded_read=len(old_packet.read_bytes())
    for path in added:
        raw=path.read_bytes();bounded_read+=len(raw)
        if bounded_read>8*2**20:raise ValueError('Source8MiB read bound')
        if path.suffix=='.py':compile(ast.parse(raw),str(path),'exec')
        sources[str(path.relative_to(ROOT))]=hashlib.sha256(raw).hexdigest()
    # Preserve all inherited reviewed source digests; runtime retains their
    # original complete rehash. Preparation never scans the inherited payloads.
    packet['source_sha256']=sources
    packet['default_off']=True
    packet['timing_classification']='Three separate fresh fixed-call diagnostic modes; source/control/wall/ranges costs separate.'
    packet['scope']=packet['scope']+' Fresh fixed first ACTING request observer timing only; original_episode_replay=False, whole_cycle_or_quality_qualified=False.'
    source_packet=write('source-packet-v2.json',packet)
    templates={};proof={};header_reads=0
    for mode,identity in actor.IDENTITIES.items():
        path=actor.d.LAB/'experiments'/identity
        if path.exists() or actor.private_tmp(identity).exists():raise ValueError('Fresh artifact/private TMP already exists')
        value=actor.build('actor',identity,actor.PORTS[mode],False)
        header_reads+=value['model_witness']['header_bytes_read']
        template=write(mode+'-held-service-template-v2.json',value)
        templates[mode]=template
        # Exercise the actual builder twice; no clone of another identity's
        # hashes/private TMP/paths is accepted as an exact fresh template.
        again=actor.build('actor',identity,actor.PORTS[mode],False)
        header_reads+=again['model_witness']['header_bytes_read']
        if value!=again:raise ValueError('Actual unchanged builder repeat mismatch')
        ns,actual=controller.prepared(mode)
        if ns['cleanup'].__code__!=controller.original.cleanup.__code__:
            raise ValueError('Original exact pidfd/private TMP cleanup altered')
        if ns['service_argv'].__code__!=controller.original.service_argv.__code__:
            raise ValueError('Original dynamic AllowedCPUs route altered')
        proof[mode]=dict(id=identity,port=actor.PORTS[mode],artifact_absent=True,private_TMP_absent=True,
            actual_build_equal=True,template_sha256=sha(template),
            current_boot=value['model_witness']['current_boot_id'],
            header_bytes_per_build=value['model_witness']['header_bytes_read'],model_payload_bytes_read=0,
            physical_GPU=value['resource_request']['physical_gpu_indices'],
            service_CPU_threads=value['resource_request']['cpu_threads'],
            host_RAM_GiB=value['resource_request']['host_ram_peak_gib_estimate'],
            exact_cleanup_and_dynamic_CPU_functions_unchanged=True)
    # Worker inverse: the sole extra runtime environment variable; request
    # inverse: original2048 ceiling and declared120s diagnostic HTTP deadline.
    original_worker=copy.deepcopy(next(n for n in actor.original._tree.body
        if isinstance(n,ast.FunctionDef) and n.name=='worker'))
    routed_worker=copy.deepcopy(actor._worker)
    changes=0
    for node in ast.walk(routed_worker):
        if isinstance(node,ast.Call):
            for index,keyword in reversed(list(enumerate(node.keywords))):
                if keyword.arg=='GRPO_LAB_ACTING_OBSERVER_PROFILE_ADMISSION':
                    node.keywords.pop(index);changes+=1
    if changes!=1 or ast.dump(routed_worker,include_attributes=False)!=ast.dump(original_worker,include_attributes=False):
        raise ValueError('Original worker inverse differs beyond profile environment')
    original_request=copy.deepcopy(next(n for n in actor.original._tree.body
        if isinstance(n,ast.FunctionDef) and n.name=='request'))
    routed_request=copy.deepcopy(actor._request)
    for node in ast.walk(routed_request):
        if isinstance(node,ast.IfExp) and ast.unparse(node.test)=="m['diagnostic_role'] == 'actor'" and isinstance(node.body,ast.Constant) and node.body.value==2048:node.body.value=128
        if isinstance(node,ast.IfExp) and isinstance(node.test,ast.Name) and node.test.id=='capacity' and isinstance(node.orelse,ast.Constant) and node.orelse.value==120:node.orelse.value=35
    if ast.dump(routed_request,include_attributes=False)!=ast.dump(original_request,include_attributes=False):
        raise ValueError('Original exact HTTP/native output request inverse failed')
    pins={str(ROOT/relative):digest for relative,digest in actor.source_pins().items()}
    pins.update({str(path):sha(path) for path in templates.values()})
    packets={}
    for mode in actor.IDENTITIES:
        prep=dict(schema='ACTING_original_fixed_call_profile_GPU_preparation_v2',
            default_off=True,dispatch_admitted=False,source_sha256=pins,
            mode=mode,decision='Measure exact native ACTING CURRENT observer latency from a fixed first original seed2 call; preserve all math/output/witness contracts.',
            command=['/usr/bin/python3',str(Path(controller.__file__).resolve()),'--run','--plan',
                str(HERE/(PREFIX+mode+'-admitted-plan-v2.json')),'--output','{output}'],
            held_service_template=dict(path=str(templates[mode]),sha256=sha(templates[mode])),
            exact_original_operand=dict(path=str(HERE/(PREFIX+'first-ACTING-original-operand-v1.json')),
                sha256=sha(HERE/(PREFIX+'first-ACTING-original-operand-v1.json'))),
            budget=dict(GPUs=[5],queue_CPU=9,service_CPU=8,controller_CPU=1,
                host_RAM_GiB=68,per_GPU_memory_MiB=30000,setup_seconds=220,
                HTTP_seconds=120,HTTP_child_wall_seconds=125,cleanup_seconds=45,
                service_hard_seconds=600,service_stop_seconds=20,controller_seconds=630,queue_seconds=650),
            aggregate_cost=dict(separate_fresh_mode_jobs=3,normal_phase_budget_seconds=1170,
                sum_three_queue_reservations_seconds=1950,not_automatic_dispatch=True),
            trace_bound=dict(ranges_only=True,first_native_calls=8,event_cap=40000,
                trace_quota_bytes=128*2**20,stop_and_retain_first_failure=True,
                profiler_synchronization_and_overhead_separate=True),
            no_GPU_model_or_service_calls_during_preparation=True,
            original_episode_deadline_seconds=1800,original_max_steps=60,
            episode_replay=False,q_sampling_thinking_and_maxoutputs_unchanged=True,
            represented_output_exactness_is_diagnostic=True,
            selected_CURRENT_parity_mean_max=[.02,.10],
            performance_or_density_or_quality_admission=False,
            root_latebinding='Add exact root source review+held GPUprep to source closure, flip only default_off/dispatch_admitted; actualMF closure additionally actualGPUAP, root_authorized_once True, retain all exact resources/command. Each mode is independently admitted; retain failures and exact child cleanup before next mode.')
        prep_path=write(mode+'-GPU-preparation-v2.json',prep)
        mf=dict(kind='diagnostic',label='grpo31_ACTING_observer_profile_'+mode+'_resume_20261009_v2',
            default_off=True,dispatch_allowed=False,root_authorized_once=False,gpus=[5],cpu_threads=9,
            worker_threads=1,max_ram_gib=68,max_gpu_memory_mib={'5':30000},timeout_seconds=650,
            diagnostic_timing=True,environment={},command=prep['command'],decision=prep['decision'],
            source_sha256={**pins,str(prep_path):sha(prep_path)})
        mf_path=write(mode+'-manifest-preparation-v2.json',mf)
        packets[mode]=dict(preparation_path=str(prep_path),preparation_sha256=sha(prep_path),
            manifest_path=str(mf_path),manifest_sha256=sha(mf_path))
    read_total=bounded_read+header_reads
    if read_total>8*2**20:raise ValueError('Combined small source/header budget exceeded')
    audit=write('fresh-source-proof-v2.json',dict(schema='ACTING_fresh_original_builder_source_proof_v2',
        packets=packets,builders=proof,worker_and_request_inverse=True,
        inherited_source_hashes_reused_without_payload_scan=True,model_payload_bytes_read=0,
        original_native_math_and_pre_post_witness_body_unchanged=True,
        original_full_runtime_source_guard_preserved=True,
        runtime_GPU_numerical_or_performance_qualification=False,
        GPU_HTTP_service_framework_calls=0,
        CPU=dict(affinity=[45],AS_limit_bytes=resource.getrlimit(resource.RLIMIT_AS)[0],
            small_source_bytes=bounded_read,header_bytes=header_reads,read_total_bytes=read_total,
            seconds=time.monotonic()-began,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)))
    print(json.dumps(dict(packets=packets,proof_sha256=sha(audit),source_count=len(pins),
        source_packet_sha256=sha(source_packet),CPU_seconds=time.monotonic()-began,read_total_bytes=read_total)))


if __name__=='__main__':main()
