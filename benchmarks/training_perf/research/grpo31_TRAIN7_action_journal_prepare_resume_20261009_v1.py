"""Source-only original TRAIN7 journal integration; prepares inert bounded jobs."""
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time
from types import SimpleNamespace
import grpo31_TRAIN7_action_journal_supervisor_resume_20261009_v1 as worker
import grpo31_TRAIN7_action_journal_service_resume_20261009_v1 as service
import grpo31_TRAIN7_action_journal_readout_resume_20261009_v1 as reader
import grpo31_TRAIN7_epoch2_retry_prepare_resume_20261008 as proof_original

H=Path(__file__).resolve().parent
ROOT=H.parents[2]
require=service.prior.d.require

def read(path):return json.loads(Path(path).read_text())
def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def link(path):return {'path':str(Path(path).resolve()),'sha256':sha(path)}
def write(path,value):
    with Path(path).open('x') as stream:json.dump(value,stream,indent=2,sort_keys=True,allow_nan=False);stream.write('\n')
    return link(path)


def main():
    began=time.monotonic()
    require(sorted(os.sched_getaffinity(0))==[45] and os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU45 source-only allocation')
    stage=H/'grpo31-TRAIN7-epoch2-action-journal-retry-prospective-source-plan-v3.json'
    require(sha(stage)=='fac83057671b81dda4bdd96e83ef73a67e60a40e591e8254741c24a67749e1fd','Exact earned journal source plan')
    stageplan=read(stage);qualified=stageplan['matched_native_journal_qualification']
    require(sha(qualified['path'])==qualified['sha256'],'Earned fixed-call qualifier remains bound')
    files=['grpo31_TRAIN7_action_journal_requests_resume_20261009_v2.py','grpo31_TRAIN7_action_journal_stream_resume_20261009_v2.py',
        'grpo31_TRAIN7_action_journal_install_resume_20261009_v2.py','grpo31_TRAIN7_action_journal_service_resume_20261009_v1.py',
        'grpo31_TRAIN7_action_journal_supervisor_resume_20261009_v1.py','grpo31_TRAIN7_action_journal_CPU_audit_resume_20261009_v1.py',
        'grpo31_TRAIN7_action_journal_readout_resume_20261009_v1.py','grpo31_TRAIN7_action_journal_prepare_resume_20261009_v1.py',
        'grpo31-TRAIN7-action-journal-site-v1/sitecustomize.py']
    pins={**stageplan['source_sha256'],str(stage):sha(stage),**{str(H/name):sha(H/name) for name in files}}
    # Exact original request/schema sources are pinned without importing a framework.
    sources=[ROOT/'benchmarks/run_one.py',ROOT/'benchmarks/resum_context.py',
        ROOT/'grpo_workstation_lab/adapters/native_current_head_capture_v1.py',ROOT/'grpo_workstation_lab/adapters/vllm30_v2_capture_tap_v2.py',
        ROOT/'grpo_workstation_lab/adapters/vllm30_capture_tap_v1.py',ROOT/'grpo_workstation_lab/adapters/single5090_capacity_numeric_v3.py',
        ROOT/'grpo_workstation_lab/adapters/single5090_capacity_numeric_v1.py',
        ROOT/'benchmarks/.venv/lib/python3.12/site-packages/vllm/v1/engine/input_processor.py',
        ROOT/'benchmarks/.venv/lib/python3.12/site-packages/vllm/entrypoints/serve/engine/serving.py',
        ROOT/'benchmarks/.venv/lib/python3.12/site-packages/vllm/entrypoints/openai/chat_completion/serving.py',
        ROOT/'benchmarks/.venv/lib/python3.12/site-packages/vllm/entrypoints/openai/completion/serving.py']
    pins.update({str(path):sha(path) for path in sources})
    budget=dict(schema='TRAIN7_ACTING_journal_explicit_artifact_budget_v1',
        original_numeric_reserve_bytes=2*2**30,original_numeric_file_byte_limit=960*2**20,
        original_numeric_row_limit=786432,additional_capture_journal_reserve_bytes=32*2**30,
        combined_capture_journal_ceiling_bytes=32*2**30,
        individual_triplet_record_guard_bytes=4096,complete_triplet_payload_guard_bytes=8192,
        original_generic_frame_ceiling_bytes=147512,source_schema_guard_frame_ceiling_bytes=24632,
        full_original_observer_row_cap_capture_plus_frames_bytes=786432*(8192+24632),
        full_original_observer_row_cap_capture_plus_frames_GiB=786432*(8192+24632)/2**30,
        per_request_journal_ceiling_bytes=16384*24632,
        per_attempt_ACTING_request_ceiling=60,remaining_prescribed_attempts=4,
        healthy_ACTING_request_ceiling_including_capacity=241,
        healthy_original_capacity_actions=16384,healthy_max_episode_actions=4*60*2048,
        complete_fixed_record_schema_extrapolation_is_not_arbitrary_request_ID_theorem=True,
        new_record_and_ID_guards_fail_closed_and_retain_failure=True,
        generic_schema_without_controlled_ID_or_payload_guards_exceeds32GiB=True,
        source_derived_summary_bound={'normal_summary_retry_requests_per_compaction':2,
            'incremental_chunks_per_compaction':128,'retries_per_incremental_chunk':2,
            'possible_SUMMARY_requests_per_compaction':256,'SUMMARY_journaling':False,
            'SUMMARY_original_caps_and_source_unchanged':True},
        actual_recipe_capture_and_journal_highwater_measurement_pending=True,
        original_model_GPU_RAM_CPU_workload_limits_unchanged=True)
    budget_link=write(H/(worker.PREFIX+'-artifact-budget-v1.json'),budget)
    pins[budget_link['path']]=budget_link['sha256']
    runtime=dict(schema='TRAIN7_per_request_action_journal_runtime_admission_v2',default_off=True,root_authorized_once=False,
        acting_only=True,policy_version='base',max_output_tokens_per_call=2048,original_capacity_output_tokens=16384,
        unchanged_SUMMARY_PP3=True,original_episode_seconds=1800,original_max_steps=60,
        per_request_journal_ceiling_bytes=budget['per_request_journal_ceiling_bytes'],combined_capture_journal_ceiling_bytes=32*2**30,
        original_numeric_reserve_bytes=2*2**30,matched_fixed_call_qualification={'path':qualified['path'],'sha256':qualified['sha256']},
        writer=link(H/files[0]),installer=link(H/files[2]),artifact_budget=budget_link,source_sha256=dict(sorted(pins.items())))
    runtime_link=write(service.RUNTIME,runtime)
    plan=read(stageplan['protected_original_preparation']['path']);old=copy.deepcopy(plan)
    templates={};inverses={}
    for name,role in [('acting','actor'),('summary','compactor')]:
        identity,port=service.IDENTITIES[role]
        current=service.build(role,identity,port,False)
        original=service.prior.build(role,identity,port,False)
        comparable=copy.deepcopy(current)
        for key in ('train7_action_journal_admission','journal_artifact_budget'):comparable.pop(key,None)
        comparable['source_sha256']=original['source_sha256'];comparable['command']=original['command']
        require(comparable==original,'Full original service builder inverse outside reviewed source/worker/journal metadata')
        require(current['actor_argv']==original['actor_argv'] and current['resource_request']==original['resource_request'],
            'Exact original model CLI, GPU/RAM/CPU/lifetime/disk resource caps')
        templates[name]=write(H/(worker.PREFIX+'-'+name+'-held-service-template-v1.json'),current)
        inverses[name]=dict(original_model_argv_resource_request_all_fields_exact=True,
            only_worker_source_command_source_closure_and_explicit_ACTING_journal_metadata_differ=True,
            journal_metadata_absent=name=='summary',original_builder=link(Path(service.prior.__file__)))
    plan.update(worker=link(Path(worker.__file__)),service_templates=templates,episode_id='GRPO31TRAIN7JOURNALE2OCT09A',
        command=['/usr/bin/python3',str(Path(worker.__file__)),'--run','--plan',str(worker.ADMITTED),'--output','{output}'],
        prospective_readouts={mode:str(H/(worker.PREFIX+'-readout-'+mode+'-preparation-v1.json')) for mode in ('audit','chunk','join')},
        journal_runtime_preparation=runtime_link,journal_artifact_budget=budget_link,
        matched_fixed_call_journal_qualification=runtime['matched_fixed_call_qualification'])
    allowed={'worker','service_templates','episode_id','command','prospective_readouts','source_sha256','CPU_proof'}
    require(all(plan[k]==value for k,value in old.items() if k not in allowed),'Every original protected episode/objective/source contract field exact')
    namespace=worker.prepared(2)
    gate=namespace['partial_gate'](plan)
    # The passive original execute prefix stops after both exact service.build
    # equalities and original lifetime/resource gates, before any actual service.
    body=proof_original.source_prefix_proof(plan,namespace,list(range(5,26)))
    require(all(body['service_manifests'][name]==dict(read(templates[name]['path']),root_authorized_once=True) for name in templates),
        'Actual original execute sees both exact NEW held builders')
    startup_tree,_,_=service.prior.d.actor_startup_tree()
    imports=[x for x in ast.walk(startup_tree) if isinstance(x,ast.ImportFrom) and x.module=='native_current_head_capture_v1']
    require(len(imports)==1,'Exactly one original head installer seam')
    imports[0].module='grpo31_TRAIN7_action_journal_install_resume_20261009_v2'
    imports[0].module='native_current_head_capture_v1'
    require(ast.dump(startup_tree,include_attributes=False)==ast.dump(service.prior.d.actor_startup_tree()[0],include_attributes=False),
        'Full original ACTING startup/math inverse after installer route')
    cpu_proof=write(H/(worker.PREFIX+'-CPU-source-proof-v1.json'),dict(schema='TRAIN7_full_journal_recipe_source_integration_proof_v1',status='PASS',
        source_plan=link(stage),fixed_call_qualification=runtime['matched_fixed_call_qualification'],
        original_earned_prefix_gate=gate,actual_passive_original_execute_prefix=body,service_builder_inverses=inverses,
        ACTING_startup_inverse_exact=True,original_SUMMARY_startup_model_argv_exact=True,
        original_supervisor_metadata_inverse=namespace['_journal_supervisor_inverse_seams'],
        old_numeric_reserve_separate_from_explicit_additional_journal_disk_reserve=True,
        actual_native_recipe_request_fsync_inventory_density_quality_performance_pending=True,
        CPU_resources={'affinity':[45],'AS_limit_bytes':resource.getrlimit(resource.RLIMIT_AS)[0],
            'wall_seconds':time.monotonic()-began,'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            'GPU_HTTP_service_Docker_framework_calls':0,'numeric_model_episode_payload_reads':0}))
    sources={**old['source_sha256'],**pins,**{x['path']:x['sha256'] for x in [runtime_link,cpu_proof,*templates.values(),link(stageplan['protected_original_preparation']['path'])]}}
    plan.update(CPU_proof=cpu_proof,source_sha256=dict(sorted(sources.items())))
    prep=write(worker.PREPARATION,plan)
    mf=read(H/'grpo31-TRAIN7-independent-epoch2-resume-20261008-manifest-preparation-v3.json')
    mf.update(label=reader.LABEL,command=plan['command'],source_sha256={**plan['source_sha256'],prep['path']:prep['sha256']},
        default_off=True,dispatch_admitted=False)
    gpu_manifest=write(H/(worker.PREFIX+'-manifest-preparation-v1.json'),mf)
    cpus={}
    for mode in ('audit','chunk','join'):
        cpu=read(H/('grpo31-TRAIN7-independent-epoch2-resume-20261008-readout-'+mode+'-preparation-v5.json'))
        cpu.update(reader=link(Path(reader.__file__)),CPU_proof=cpu_proof,
            GPU_exact_manifest_path=str(H/(worker.PREFIX+'-manifest-admitted-v1.json')),
            GPU_exact_admitted_plan_path=str(worker.ADMITTED),
            source_sha256={**sources,prep['path']:prep['sha256'],gpu_manifest['path']:gpu_manifest['sha256']},
            command=['/usr/bin/python3',str(Path(reader.__file__)),'--run','--mode',mode,'--epoch','2','--plan','{root_earned_exact_admitted_plan}','--output','{root_append_only_actual_output}'])
        cpus[mode]=write(H/(worker.PREFIX+'-readout-'+mode+'-preparation-v1.json'),cpu)
    result={'GPU_preparation':prep,'GPU_manifest_preparation':gpu_manifest,'CPU_preparations':cpus,'runtime':runtime_link,
        'source_proof':cpu_proof,'artifact_budget':budget_link,'default_off':True,'dispatch_admitted':False,
        'root_review_required_for_explicit_32GiB_additional_artifact_reserve':True,
        'actual_fullrecipe_runtime_and_postrun_qualification_pending':True}
    ready=write(H/(worker.PREFIX+'-root-ready-guide-v1.json'),result)
    print(json.dumps({'root_ready_guide':ready,**result}))

if __name__=='__main__':main()
