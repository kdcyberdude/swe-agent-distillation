"""Held v4 metadata and real queue-admission metadata regression, no leases."""
import copy
from datetime import datetime, timezone
import dis
import importlib.util
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time
from types import FunctionType
import grpo31_TRAIN7_action_journal_prepare_resume_20261009_v3 as prior
import grpo31_TRAIN7_action_journal_supervisor_resume_20261009_v4 as worker
import grpo31_TRAIN7_action_journal_readout_resume_20261009_v4 as reader

H=prior.H
ROOT=prior.ROOT
PREFIX=worker.PREFIX
FAILED=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/grpo31_TRAIN7_fastapi13786_epoch2_action_journal_resume_20261009_v3'
require=prior.require
read=prior.read
sha=prior.sha
link=prior.link
write=prior.write

def real_manifest_proof(held,manifest):
    """Execute the real gate through every metadata/hash check, before leases."""
    namespace=worker.prepared(2);gate=namespace['queue_admission']
    lines=[];line=None
    for instruction in dis.get_instructions(gate):
        if instruction.starts_line is not None:line=instruction.starts_line
        if instruction.opname=='STORE_FAST' and instruction.argval=='inventory':lines.append(line)
    require(len(lines)==1,'Exactly one actual admission lease inventory boundary')
    boundary=lines[0]
    spec=importlib.util.spec_from_file_location('source_only_gpu_queue_v4',ROOT/'benchmarks/training_perf/gpu_queue.py')
    queue=importlib.util.module_from_spec(spec);spec.loader.exec_module(queue)
    fixture=H/(PREFIX+'-MF-source-fixtures-v4');fixture.mkdir(mode=0o700)
    class MetadataComplete(BaseException):pass
    def trace(frame,event,arg):
        if frame.f_code is gate.__code__ and event=='line' and frame.f_lineno==boundary:
            raise MetadataComplete('ACTUAL_ALL_METADATA_AND_SOURCE_HASH_CHECKS_COMPLETE_BEFORE_LEASE_INVENTORY')
        return trace
    results=[]
    cases=[('positive',None,None),('missing_dispatch_allowed',None,('delete','dispatch_allowed')),
        ('dispatch_allowed_false',None,('set','dispatch_allowed',False)),
        ('root_authorized_false',None,('set','root_authorized_once',False)),
        ('wrong_command',None,('set','command',['/usr/bin/python3',str(Path(worker.__file__)),'--run','WRONG'])),
        ('wrong_gpus',None,('set','gpus',[1,2,3,4])),('wrong_kind',None,('set','kind','performance')),
        ('wrong_diagnostic_scope',None,('set','diagnostic_timing',False)),
        ('wrong_timeout',None,('set','timeout_seconds',3599)),('wrong_cpu',None,('set','cpu_threads',20)),
        ('wrong_ram',None,('set','max_ram_gib',143)),('wrong_environment',None,('set','environment',{'NCCL_DEBUG':'INFO'})),
        ('wrong_gpu_memory',None,('set','max_gpu_memory_mib',{'2':23000,'3':23000,'4':23000,'5':29999})),
        ('wrong_source_map',None,('set','source_sha256',{})),('invalid_label',None,('set','label','invalid label')),
        ('wrong_held_label',None,('set','label','valid_but_wrong_label')),
        ('MF_default_off_true',None,('set','default_off',True)),('MF_dispatch_admitted_false',None,('set','dispatch_admitted',False)),
        ('AP_default_off_true',('set','default_off',True),None),('AP_dispatch_admitted_false',('set','dispatch_admitted',False),None),
        ('AP_objective_changed',('set','original_objective',dict(held['original_objective'],max_steps=59)),None),
        ('AP_source_omitted',('set','source_sha256',{}),None),('AP_extra_field',('set','UNREVIEWED',True),None),
        ('review_bad_hash',('review_bad_hash',),None),('added_source_bad_hash',('added_source_bad_hash',),None)]
    def mutate(value,change):
        if change and change[0]=='set':value[change[1]]=change[2]
        elif change and change[0]=='delete':del value[change[1]]
    for name,plan_change,job_change in cases:
        case=fixture/name;case.mkdir(mode=0o700)
        held_path=case/'held-v4.json';held_link=write(held_path,held)
        review=write(case/'source-only-root-review-fixture.json',{'source_fixture_only':True,'actual_root_authorization':False})
        plan=dict(held,default_off=False,dispatch_admitted=True,root_source_admission=review,
            source_sha256={**held['source_sha256'],str(worker.PREPARATION):sha(worker.PREPARATION),
                held_link['path']:held_link['sha256'],review['path']:review['sha256']})
        mutate(plan,plan_change)
        if plan_change and plan_change[0]=='review_bad_hash':plan['root_source_admission']=dict(review,sha256='0'*64)
        if plan_change and plan_change[0]=='added_source_bad_hash':
            payload=case/'bad-source.txt'
            with payload.open('x') as stream:stream.write('SYNTHETIC bad source digest\n')
            plan['source_sha256'][str(payload)]='0'*64
        plan_path=case/worker.ADMITTED.name;plan_link=write(plan_path,plan)
        job=dict(manifest,default_off=False,dispatch_admitted=True,dispatch_allowed=True,
            command=['/usr/bin/python3',str(Path(worker.__file__)),'--run','--plan',str(plan_path),'--output','{output}'],
            source_sha256={**plan['source_sha256'],plan_link['path']:plan_link['sha256']})
        mutate(job,job_change);job_link=write(case/'job.json',job)
        function=FunctionType(gate.__code__,dict(gate.__globals__,HERE=case,PREPARATION=held_path),gate.__name__,gate.__defaults__,gate.__closure__)
        caught=None;reached=False;stage=None
        try:
            # These three fields are protected in the concrete held MF and its
            # eventual archive; the original gate separately requires allowed.
            stage='held_manifest_and_queue_schema'
            require(job['label']==reader.LABEL and job['default_off'] is False and job['dispatch_admitted'] is True,
                'Exact held MF label/default_off/dispatch_admitted contract')
            queue.validate(job,verify_sources=name=='positive')
            stage='actual_original_queue_admission_metadata_and_hashes'
            saved_trace=sys.gettrace();sys.settrace(trace)
            try:function(case/'worker',plan_path)
            finally:sys.settrace(saved_trace)
        except MetadataComplete:reached=True
        except (ValueError,KeyError) as exc:caught={'type':type(exc).__name__,'message':str(exc),'stage':stage}
        if name=='positive':require(reached and caught is None,'All actual original metadata/hash gates must pass')
        else:require(not reached and caught is not None,'Concrete negative must reject before lease boundary: '+name)
        results.append({'case':name,'reached_actual_post_hash_pre_lease_boundary':reached,'rejection':caught,
            'fixture_held':held_link,'fixture_AP':plan_link,'fixture_job':job_link})
    return {'real_original_gate_function_code_unchanged':True,'all_reads_and_SHA_functions_real_and_unstubbed':True,
        'only_globals_relocated_to_concrete_private_source_fixture':['HERE','PREPARATION'],
        'actual_metadata_and_all_payload_source_hashes_checked':True,'queue_validate_positive_verify_sources':True,
        'before_lease_inventory_line':boundary,'lease_lock_inventory_ownership_pidfd_and_dispatch_qualification_pending_at_actual_run':True,
        'actual_leases_GPU_services_network_framework_and_queue_operations':0,'results':results}

def main():
    began=time.monotonic()
    require(os.sched_getaffinity(0)=={44} and os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU44 source-only')
    require(resource.getrlimit(resource.RLIMIT_AS)[0]<=768*2**20,'AS<=768MiB')
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Source180s')));signal.alarm(180)
    receipt=read(FAILED/'receipt.json');log=(FAILED/'log.txt').read_text()
    require(receipt['exit_code']==1 and "KeyError: 'dispatch_allowed'" in log and not (FAILED/'worker/result.json').exists(),
        'Retain exact original pre-service manifest admission failure')
    old=read(H/(PREFIX+'-preparation-v3.json'));plan=copy.deepcopy(old)
    source_inverses={}
    for role,seams in {'supervisor':[("PREFIX+'-preparation-v3.json'","PREFIX+'-preparation-v4.json'"),
        ("PREFIX+'-admitted-plan-v3.json'","PREFIX+'-admitted-plan-v4.json'")],
        'readout':[('action_journal_supervisor_resume_20261009_v3','action_journal_supervisor_resume_20261009_v4'),
            ("action_journal_resume_20261009_v3'","action_journal_resume_20261009_v4'"),
            ("PREFIX+'-manifest-preparation-v3.json'","PREFIX+'-manifest-preparation-v4.json'"),
            ("'-admitted-plan-v3.json'","'-admitted-plan-v4.json'"),("item.value='-preparation-v3.json'","item.value='-preparation-v4.json'")]}.items():
        before=H/('grpo31_TRAIN7_action_journal_'+role+'_resume_20261009_v3.py')
        after=H/('grpo31_TRAIN7_action_journal_'+role+'_resume_20261009_v4.py');restored=after.read_text()
        for old_value,new_value in seams:require(restored.count(new_value)==1,'Exact metadata seam');restored=restored.replace(new_value,old_value)
        require(restored==before.read_text(),'Full source inverse exact: '+role)
        source_inverses[role]={'before':link(before),'after':link(after),'seams':len(seams),'entire_source_inverse_exact':True}
    files=[Path(worker.__file__),Path(reader.__file__),Path(__file__).resolve(),FAILED/'receipt.json',FAILED/'log.txt',
        H/(PREFIX+'-manifest-admitted-v3.json'),H/(PREFIX+'-admitted-plan-v3.json'),H/(PREFIX+'-root-admission-guide-v7.json')]
    for role,template in old['service_templates'].items():
        held=read(template['path']);require(not Path(held['resource_request']['artifact_root']).exists()
            and not Path(held['private_TMP']).exists(),'Unused v3 service namespace remains fresh: '+role)
    require(not (ROOT/'grpo_workstation_lab/experiments'/old['episode_id']).exists(),'Unused episode namespace remains fresh')
    plan.update(worker=link(Path(worker.__file__)),command=['/usr/bin/python3',str(Path(worker.__file__)),'--run','--plan',str(worker.ADMITTED),'--output','{output}'],
        prospective_readouts={mode:str(H/(PREFIX+'-readout-'+mode+'-preparation-v4.json')) for mode in ('audit','chunk','join')})
    namespace=worker.prepared(2);gate=namespace['partial_gate'](plan)
    body=prior.original_proof.source_prefix_proof(plan,namespace,list(range(5,26)))
    cli=FunctionType(prior.cli_proof.__code__,dict(prior.cli_proof.__globals__,worker=worker),prior.cli_proof.__name__)()
    proof=write(H/(PREFIX+'-CPU-source-proof-v4.json'),{'schema':'TRAIN7_journal_v4_metadata_source_proof','status':'PASS',
        'actual_v3_receipt':link(FAILED/'receipt.json'),'actual_v3_log':link(FAILED/'log.txt'),'v3_has_no_worker_phase_service_episode_or_reward_credit':True,
        'source_inverses':source_inverses,'original_prefix_gate':gate,'passive_actual_original_execute_prefix':body,'actual_CLI':cli,
        'capacity_only_fix_service_runtime_journal_math_objective_and_resources_unchanged':True,'unused_C_service_and_episode_namespaces_reused':True,
        'GPU_service_framework_model_or_queue_calls':0})
    allowed={'worker','command','prospective_readouts','source_sha256','CPU_proof','created_utc'}
    require(all(plan[key]==value for key,value in old.items() if key not in allowed),'All protected original fields unchanged')
    sources={**old['source_sha256'],**{str(path):sha(path) for path in files},proof['path']:proof['sha256']}
    plan.update(CPU_proof=proof,source_sha256=dict(sorted(sources.items())),created_utc=datetime.now(timezone.utc).isoformat())
    prep=write(worker.PREPARATION,plan)
    mf=read(H/(PREFIX+'-manifest-preparation-v3.json'))
    mf.update(label=reader.LABEL,command=plan['command'],default_off=True,dispatch_admitted=False,dispatch_allowed=False,
        source_sha256={**plan['source_sha256'],prep['path']:prep['sha256']})
    manifest=write(H/(PREFIX+'-manifest-preparation-v4.json'),mf)
    cpus={}
    for mode in ('audit','chunk','join'):
        cpu=read(H/(PREFIX+'-readout-'+mode+'-preparation-v3.json'))
        cpu.update(reader=link(Path(reader.__file__)),CPU_proof=proof,GPU_exact_manifest_path=str(H/(PREFIX+'-manifest-admitted-v4.json')),
            GPU_exact_admitted_plan_path=str(worker.ADMITTED),source_sha256={**sources,prep['path']:prep['sha256'],manifest['path']:manifest['sha256']},
            command=['/usr/bin/python3',str(Path(reader.__file__)),'--run','--mode',mode,'--epoch','2','--plan','{root_earned_exact_admitted_plan}',
                '--output','{root_append_only_actual_output}'])
        cpus[mode]=write(H/(PREFIX+'-readout-'+mode+'-preparation-v4.json'),cpu)
    constants=tuple('-preparation-v4.json' if item=='-preparation-v3.json' else item for item in prior.cpu_route_proof.__code__.co_consts)
    cpu_routes=FunctionType(prior.cpu_route_proof.__code__.replace(co_consts=constants),
        dict(prior.cpu_route_proof.__globals__,reader=reader),prior.cpu_route_proof.__name__)()
    actual=real_manifest_proof(plan,mf)
    report=write(H/(PREFIX+'-actual-MF-admission-source-proof-v4.json'),{'schema':'TRAIN7_real_original_MF_metadata_admission_proof_v4',
        'status':'PASS','actual_MF_admission':actual,'CPU_routes':cpu_routes,'final_held_prep':prep,'final_held_manifest':manifest,
        'source_only_does_not_authorize_dispatch':True,
        'CPU':{'affinity':[44],'AS_limit_bytes':resource.getrlimit(resource.RLIMIT_AS)[0],'seconds':time.monotonic()-began,
            'proc_status':{line.split(':')[0]:line.split(':')[1].strip() for line in Path('/proc/self/status').read_text().splitlines()
                if line.startswith(('VmHWM:','VmRSS:','VmPeak:','VmSize:'))}}})
    guide=read(H/(PREFIX+'-root-admission-guide-v7.json'))
    guide.update(schema='TRAIN7_original_epoch2_action_journal_MF_contract_root_admission_v8',previous_guide=link(H/(PREFIX+'-root-admission-guide-v7.json')),
        GPU_preparation=prep,GPU_manifest_preparation=manifest,CPU_preparations=cpus,source_proof=proof,actual_MF_contract_proof=report,
        GPU_label=reader.LABEL,exact_GPU_admitted_path=str(worker.ADMITTED),exact_GPU_manifest_path=str(H/(PREFIX+'-manifest-admitted-v4.json')),
        GPU_receipt={'path':str(reader.JOB/'receipt.json'),'sha256':None},complete_phase_result={'path':str(reader.JOB/'worker/result.json'),'sha256':None},
        root_admission_controller_files={'admitted_plan':str(worker.ADMITTED),'manifest':str(H/(PREFIX+'-manifest-admitted-v4.json'))},
        retained_v3_MF_failure={'receipt':link(FAILED/'receipt.json'),'log':link(FAILED/'log.txt')},
        exact_source_change='Only NEW v4 source/admission/readout paths; v3 capacity-only CLI fix and unused service C namespaces reused unchanged.',
        root_supplementary_source_pins={report['path']:report['sha256']},source_count_GPU_plan=len(sources),source_count_GPU_manifest=len(mf['source_sha256']))
    guide['GPU_root_admission'].update(flags={'default_off':False,'dispatch_admitted':True},
        manifest_required_flags={'default_off':False,'dispatch_admitted':True,'dispatch_allowed':True,'root_authorized_once':True},
        dispatch_allowed_is_manifest_only_do_not_add_to_AP=True,
        source_closure='Retain every held v4 pin. AP changes only default_off/dispatch_admitted/source_sha256 and adds root_source_admission. Append held prep, exact review, final guide and actual-MF proof pins. MF source map equals AP source map plus AP pin. Flip MF default_off=False, dispatch_admitted=True, dispatch_allowed=True; preserve root_authorized_once=True and every other held MF field, especially exact label, argv and resource limits.')
    guide['CPU_root_admission']['mode_routes']=cpu_routes
    guide['required_order'][0]='Root admission of concrete held v4 AP/MF with all required flags and exact source equality; actual leases/owner/pidfd gates remain mandatory.'
    guide_link=write(H/(PREFIX+'-root-admission-guide-v8.json'),guide)
    print(json.dumps({'guide':guide_link,'GPU_preparation':prep,'GPU_manifest_preparation':manifest,'real_MF_source_proof':report,
        'CPU_preparations':cpus,'seconds':time.monotonic()-began}))

if __name__=='__main__':main()
