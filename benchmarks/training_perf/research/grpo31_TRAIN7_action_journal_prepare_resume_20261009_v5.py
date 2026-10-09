"""Held exact current capacity fix, original resources and real admission proof."""
import ast
import copy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time
from types import FunctionType
import grpo31_TRAIN7_action_journal_prepare_resume_20261009_v4 as prior
import grpo31_TRAIN7_action_journal_supervisor_resume_20261009_v5 as worker
import grpo31_TRAIN7_action_journal_service_resume_20261009_v5 as service
import grpo31_TRAIN7_action_journal_readout_resume_20261009_v5 as reader
import grpo31_TRAIN7_action_journal_capacity_CPU_fixture_resume_20261009_v5 as fixture
import grpo31_TRAIN7_action_journal_fork_resume_20261009_v5 as fork

H=prior.H; ROOT=prior.ROOT; PREFIX=worker.PREFIX
require=prior.require; read=prior.read; sha=prior.sha; link=prior.link; write=prior.write
FAILED=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/grpo31_TRAIN7_fastapi13786_epoch2_action_journal_resume_20261009_v4'


def inverse_proof():
    result={}
    for role,(version,seams) in fork.SEAMS.items():
        before=H/('grpo31_TRAIN7_action_journal_'+role+'_resume_20261009_'+version+'.py')
        after=H/('grpo31_TRAIN7_action_journal_'+role+'_resume_20261009_v5.py')
        restored=after.read_text()
        if role in ('CPU_audit','service'):
            seams=[item for item in seams if 'runtime-admission-' not in item[0]]
            count=restored.count('runtime-admission-v5.json')
            require(count==(4 if role=='CPU_audit' else 3),'Exact runtime authority route count')
            restored=restored.replace('runtime-admission-v5.json','runtime-admission-v2.json')
        for old,new in reversed(seams):
            require(restored.count(new)==1,'Exact source inverse seam '+new);restored=restored.replace(new,old)
        require(restored==before.read_text(),'Complete protected source inverse '+role)
        result[role]={'before':link(before),'after':link(after),'complete_inverse_exact':True,'seams':len(seams)}
    site=H/'grpo31-TRAIN7-action-journal-site-v5/sitecustomize.py'
    require(site.read_text().replace('action_journal_install_resume_20261009_v5',
        'action_journal_install_resume_20261009_v2')==(H/'grpo31-TRAIN7-action-journal-site-v2/sitecustomize.py').read_text(),
        'Original startup source inverse outside sole installer import route')
    result['site']={'after':link(site),'complete_inverse_exact':True,'seams':1}
    return result


def main():
    began=time.monotonic()
    require(os.sched_getaffinity(0)=={46} and os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU46 source-only')
    require(resource.getrlimit(resource.RLIMIT_AS)[0]<=768*2**20,'AS<=768MiB')
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Source180s')));signal.alarm(180)
    failure=read(H/'grpo31-current-capacity-registration-first-error-resume-20261009-result-v1.json')
    for key in ('actual_GPU_receipt','actual_phase_result','ACTING_error_log','actual_original_request_body'):
        require(sha(failure[key]['path'])==failure[key]['sha256'],'Exact retained capacity first-error source '+key)
    receipt=read(failure['actual_GPU_receipt']['path']);phase=read(failure['actual_phase_result']['path'])
    require(receipt['exit_code']==1 and not phase['completed'] and phase['episode_directory'] is None
        and not phase['attempt_results'],'Retained C1 earns no capacity, episode or learner')
    require('Only first unchanged exact balanced capacity request permits 16384 outputs' in
        Path(failure['ACTING_error_log']['path']).read_text(),'Exact first local wrong shape registration')
    old=read(H/(PREFIX+'-preparation-v4.json'));plan=copy.deepcopy(old)
    small_bytes=0;deferred=[]
    for path,digest in old['source_sha256'].items():
        size=Path(path).stat().st_size
        if size>64*2**20:deferred.append({'path':path,'sha256':digest,'bytes':size});continue
        require(sha(path)==digest,'Frozen inherited source changed '+path);small_bytes+=size
    inverse=inverse_proof()
    files=[Path(worker.__file__),Path(service.__file__),Path(reader.__file__),Path(fixture.__file__),Path(fork.__file__),Path(__file__).resolve(),
        H/'grpo31_TRAIN7_action_journal_requests_resume_20261009_v5.py',H/'grpo31_TRAIN7_action_journal_install_resume_20261009_v5.py',
        H/'grpo31_TRAIN7_action_journal_CPU_audit_resume_20261009_v5.py',H/'grpo31-TRAIN7-action-journal-site-v5/sitecustomize.py',
        H/'grpo31-current-capacity-registration-first-error-resume-20261009-result-v1.json',
        H/(PREFIX+'-preparation-v4.json'),H/(PREFIX+'-manifest-preparation-v4.json'),
        H/(PREFIX+'-admitted-plan-v4.json'),H/(PREFIX+'-manifest-admitted-v4.json'),H/(PREFIX+'-root-admission-guide-v8.json'),
        *[Path(failure[key]['path']) for key in ('actual_GPU_receipt','actual_phase_result','ACTING_error_log','actual_original_request_body')]]
    pins={**old['source_sha256'],**{str(path):sha(path) for path in files}}
    budget=read(old['journal_artifact_budget']['path']);old_budget=copy.deepcopy(budget)
    require(budget['healthy_original_capacity_actions']==16384,'Only wrong capacity budget descriptor corrected')
    budget['healthy_original_capacity_actions']=8
    require(all(budget[key]==value for key,value in old_budget.items() if key!='healthy_original_capacity_actions'),
        'All original finite codec/counter byte ceilings unchanged')
    budget_link=write(H/(PREFIX+'-artifact-budget-v5.json'),budget)
    runtime=read(old['journal_runtime_preparation']['path']);old_runtime=copy.deepcopy(runtime)
    runtime.update(schema='TRAIN7_per_request_action_journal_runtime_admission_v5',original_capacity_output_tokens=8,
        writer=link(H/'grpo31_TRAIN7_action_journal_requests_resume_20261009_v5.py'),
        installer=link(H/'grpo31_TRAIN7_action_journal_install_resume_20261009_v5.py'),artifact_budget=budget_link,
        source_sha256={**runtime['source_sha256'],**pins,budget_link['path']:budget_link['sha256']})
    require(all(runtime[key]==value for key,value in old_runtime.items()
        if key not in ('schema','original_capacity_output_tokens','writer','installer','artifact_budget','source_sha256')),
        'Original episode/counter/VRAM/quality runtime fields unchanged')
    runtime_link=write(service.RUNTIME,runtime)
    cap=fixture.run(service,runtime,read(failure['actual_original_request_body']['path']))
    templates={};builders={};fresh=[]
    for name,role in [('acting','actor'),('summary','compactor')]:
        identity,port=service.IDENTITIES[role];actual=service.build(role,identity,port,False)
        original=service.prior.build(role,identity,port,False);restored=copy.deepcopy(actual)
        for key in ('train7_action_journal_admission','journal_artifact_budget'):restored.pop(key,None)
        for key in ('command','source_sha256'):restored[key]=original[key]
        restored['resource_request']['disk_output_quota_gib']=original['resource_request']['disk_output_quota_gib']
        require(restored==original and actual['actor_argv']==original['actor_argv'],'Original full builder/model argv inverse')
        require(not Path(actual['resource_request']['artifact_root']).exists() and not Path(actual['private_TMP']).exists(),
            'New D service artifact/TMP namespace fresh '+name)
        templates[name]=write(H/(PREFIX+'-'+name+'-held-service-template-v5.json'),actual)
        builders[name]={'full_original_builder_inverse_exact':True,'model_argv_GPU_RAM_CPU_lifetime_unchanged':True}
        fresh.append({'role':name,'id':identity,'port':port,'artifact':actual['resource_request']['artifact_root'],
            'private_TMP':actual['private_TMP'],'artifact_and_TMP_absent':True})
    plan.update(worker=link(Path(worker.__file__)),service_templates=templates,episode_id='GRPO31TRAIN7JOURNALE2OCT09D',
        command=['/usr/bin/python3',str(Path(worker.__file__)),'--run','--plan',str(worker.ADMITTED),'--output','{output}'],
        prospective_readouts={mode:str(H/(PREFIX+'-readout-'+mode+'-preparation-v5.json')) for mode in ('audit','chunk','join')},
        journal_runtime_preparation=runtime_link,journal_artifact_budget=budget_link)
    allowed={'worker','service_templates','episode_id','command','prospective_readouts','source_sha256','CPU_proof',
        'journal_runtime_preparation','journal_artifact_budget','created_utc'}
    require(all(plan[key]==value for key,value in old.items() if key not in allowed),
        'All original task/seeds/earned prefix/objective/controller/resource fields unchanged')
    require(not (ROOT/'grpo_workstation_lab/experiments'/plan['episode_id']).exists(),'Fresh episode D namespace')
    namespace=worker.prepared(2);gate=namespace['partial_gate'](plan)
    body=prior.prior.original_proof.source_prefix_proof(plan,namespace,list(range(5,26)))
    require(all(body['service_manifests'][name]==dict(read(templates[name]['path']),root_authorized_once=True) for name in templates),
        'Actual unchanged original execution prefix sees exact fresh v5 held builders')
    cli=FunctionType(prior.prior.cli_proof.__code__,dict(prior.prior.cli_proof.__globals__,worker=worker),prior.prior.cli_proof.__name__)()
    proof=write(H/(PREFIX+'-CPU-source-proof-v5.json'),{'schema':'TRAIN7_exact_current_full_prefill_capacity_source_proof_v5',
        'status':'PASS','retained_v4_failure':link(H/'grpo31-current-capacity-registration-first-error-resume-20261009-result-v1.json'),
        'v4_C1_has_no_capacity_episode_or_learner_credit':True,'source_inverses':inverse,'capacity_and_real_callback_fixtures':cap,
        'original_prefix_gate':gate,'passive_actual_original_execute_prefix':body,'actual_CLI':cli,'service_builder_inverses':builders,
        'fresh_services':fresh,'all_inherited_small_sources_verified_bytes':small_bytes,'deferred_large_sources':deferred,
        'correct_current_original_capacity':{'input_tokens':32760,'output_tokens':8,'ignore_eos':True,'seed':42},
        'old_balanced_capacity_fixture_rejected':True,'episode_2048_60steps_1800seconds_K6_q_grader_seeds_unchanged':True,
        'counter32GiB_only_codec_materializations_frames_and_markers':True,'numeric2GiB_is_VRAM_not_disk':True,
        'actual_recipe_quality_performance_or_hardware_limit_admission':False,'GPU_service_model_framework_or_queue_calls':0})
    sources={**pins,**{item['path']:item['sha256'] for item in [budget_link,runtime_link,proof,*templates.values()]}}
    plan.update(CPU_proof=proof,source_sha256=dict(sorted(sources.items())),created_utc=datetime.now(timezone.utc).isoformat())
    prep=write(worker.PREPARATION,plan)
    mf=read(H/(PREFIX+'-manifest-preparation-v4.json'))
    mf.update(label=reader.LABEL,command=plan['command'],default_off=True,dispatch_admitted=False,dispatch_allowed=False,
        source_sha256={**plan['source_sha256'],prep['path']:prep['sha256']})
    manifest=write(H/(PREFIX+'-manifest-preparation-v5.json'),mf)
    cpus={}
    for mode in ('audit','chunk','join'):
        cpu=read(H/(PREFIX+'-readout-'+mode+'-preparation-v4.json'))
        cpu.update(reader=link(Path(reader.__file__)),CPU_proof=proof,GPU_exact_manifest_path=str(H/(PREFIX+'-manifest-admitted-v5.json')),
            GPU_exact_admitted_plan_path=str(worker.ADMITTED),source_sha256={**sources,prep['path']:prep['sha256'],manifest['path']:manifest['sha256']},
            command=['/usr/bin/python3',str(Path(reader.__file__)),'--run','--mode',mode,'--epoch','2',
                '--plan','{root_earned_exact_admitted_plan}','--output','{root_append_only_actual_output}'])
        cpus[mode]=write(H/(PREFIX+'-readout-'+mode+'-preparation-v5.json'),cpu)
    fn=prior.prior.cpu_route_proof
    code=fn.__code__.replace(co_consts=tuple('-preparation-v5.json' if x=='-preparation-v3.json' else x for x in fn.__code__.co_consts))
    routes=FunctionType(code,dict(fn.__globals__,reader=reader),fn.__name__)()
    fn=prior.real_manifest_proof
    code=fn.__code__.replace(co_consts=tuple({'-MF-source-fixtures-v4':'-MF-source-fixtures-v5',
        'held-v4.json':'held-v5.json','source_only_gpu_queue_v4':'source_only_gpu_queue_v5'}.get(x,x)
        if isinstance(x,str) else x for x in fn.__code__.co_consts))
    actual=FunctionType(code,dict(fn.__globals__,worker=worker,reader=reader),fn.__name__)(plan,mf)
    report=write(H/(PREFIX+'-actual-MF-admission-source-proof-v5.json'),{'schema':'TRAIN7_real_original_MF_metadata_admission_proof_v5',
        'status':'PASS','actual_MF_admission':actual,'CPU_routes':routes,'final_held_prep':prep,'final_held_manifest':manifest,
        'source_only_does_not_authorize_dispatch':True,'CPU':{'affinity':[46],'AS_limit_bytes':resource.getrlimit(resource.RLIMIT_AS)[0],
            'seconds':time.monotonic()-began,'proc_status':{line.split(':')[0]:line.split(':')[1].strip()
                for line in Path('/proc/self/status').read_text().splitlines() if line.startswith(('VmHWM:','VmRSS:','VmPeak:','VmSize:'))}}})
    guide=read(H/(PREFIX+'-root-admission-guide-v8.json'))
    guide.update(schema='TRAIN7_original_epoch2_exact_current_capacity_root_admission_v5',recorded_utc=datetime.now(timezone.utc).isoformat(),
        previous_guide=link(H/(PREFIX+'-root-admission-guide-v8.json')),GPU_preparation=prep,GPU_manifest_preparation=manifest,
        CPU_preparations=cpus,source_proof=proof,actual_MF_contract_proof=report,CPU_route_source_proof=report,runtime=runtime_link,
        artifact_budget=budget_link,capacity_episode_registration_source_proof=proof,source_inverse_and_actual_capacity_regression=proof,
        GPU_label=reader.LABEL,exact_GPU_admitted_path=str(worker.ADMITTED),exact_GPU_manifest_path=str(H/(PREFIX+'-manifest-admitted-v5.json')),
        GPU_receipt={'path':str(reader.JOB/'receipt.json'),'sha256':None},complete_phase_result={'path':str(reader.JOB/'worker/result.json'),'sha256':None},
        root_admission_controller_files={'admitted_plan':str(worker.ADMITTED),'manifest':str(H/(PREFIX+'-manifest-admitted-v5.json'))},
        retained_v4_original_capacity_registration_failure=failure,
        exact_source_change='Only capacity registration/installer/audit descriptor16384P+16384T becomes actual original32760P+8T; fresh D service and v5 authority routes. Original episode/math/K6/seeds/resources unchanged.',
        correct_original_capacity={'input_tokens':32760,'output_tokens':8,'seed':42,'ignore_eos':True},
        root_supplementary_source_pins={report['path']:report['sha256']},source_count_GPU_plan=len(sources),source_count_GPU_manifest=len(mf['source_sha256']),
        root_review_CPU_resource_bound={'CPU':43,'AS_GiB':3,'seconds':90},large_source_hashes_deferred_to_bounded_root_queue_and_worker=deferred)
    guide['GPU_root_admission']['resource_exception']='ACTING disk admission allowance16→32GiB;32GiB source counter covers codec files only. Conservative root whole-service disk reservation66GiB. Original numeric2GiB is VRAM headroom.'
    guide['GPU_root_admission']['source_closure']='Retain every held v5 pin. AP changes only default_off/dispatch_admitted/source_sha256 and adds root_source_admission. Append held prep, exact review, final guide and actual-MF proof pins. MF source map equals AP source map plus AP pin. Flip MF default_off=False, dispatch_admitted=True, dispatch_allowed=True; preserve root_authorized_once=True and every other held MF field, exact label, argv and caps.'
    guide['CPU_root_admission']['mode_routes']=routes
    guide['required_order'][0]='Root admission of concrete held v5 AP/MF and fresh D service namespaces with exact flags/source equality; live leases/owner/pidfd gates remain mandatory.'
    guide_link=write(H/(PREFIX+'-root-admission-guide-v5-exact-current-capacity.json'),guide)
    print(json.dumps({'guide':guide_link,'GPU_preparation':prep,'GPU_manifest_preparation':manifest,'source_proof':proof,
        'real_MF_source_proof':report,'CPU_preparations':cpus,'default_off':True,'dispatch_admitted':False,'seconds':time.monotonic()-began}))


if __name__=='__main__':main()
