"""Append-only source proof and held packet for the capacity-only epoch route fix."""
import builtins
import contextlib
import copy
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import resource
import signal
import socket
import subprocess
import sys
import tempfile
import time
from types import FunctionType, SimpleNamespace

FORBIDDEN=('torch','numpy','vllm','transformers','triton','litellm','minisweagent')
original_import=builtins.__import__
def source_import(name,*args,**kwargs):
    if name.split('.')[0] in FORBIDDEN:raise ValueError('Source-only framework import tripwire: '+name)
    return original_import(name,*args,**kwargs)
builtins.__import__=source_import

import grpo31_TRAIN7_action_journal_supervisor_resume_20261009_v3 as worker
import grpo31_TRAIN7_action_journal_service_resume_20261009_v3 as service
import grpo31_TRAIN7_action_journal_readout_resume_20261009_v3 as reader
import grpo31_TRAIN7_epoch2_retry_prepare_resume_20261008 as original_proof

H=Path(__file__).resolve().parent
ROOT=H.parents[2]
PREFIX=worker.PREFIX
FAILED=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/grpo31_TRAIN7_fastapi13786_epoch2_action_journal_resume_20261009_v2'
require=reader.require

def read(path):return json.loads(Path(path).read_text())
def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def link(path):return {'path':str(Path(path).resolve()),'sha256':sha(path)}
def write(path,value):
    with Path(path).open('x') as stream:json.dump(value,stream,indent=2,sort_keys=True,allow_nan=False);stream.write('\n')
    return link(path)

def cli_proof():
    """Run the actual v3 CLI against declared passive endpoints, never services."""
    calls=[];epochs=[]
    real_prepared=worker.prepared
    for epoch in (0,1,3,4,5):
        try:real_prepared(epoch)
        except ValueError:pass
        else:raise ValueError('Episode epoch restriction weakened')
    def passive(epoch):
        require(epoch==2,'Capacity and run must both select original pending epoch2')
        epochs.append(epoch)
        return {'execute':lambda output,path:calls.append({'kind':'run','output':str(output),'plan':str(path)}),
            'service':SimpleNamespace(request=lambda manifest,output,capacity:calls.append(
                {'kind':'capacity','manifest':str(manifest),'output':str(output),'capacity':capacity}))}
    def forbidden(*args,**kwargs):raise ValueError('No process, socket, service or model execution in source fixture')
    saved_argv=sys.argv
    old_run,old_popen,old_connect,old_system=subprocess.run,subprocess.Popen,socket.create_connection,os.system
    negatives=[]
    try:
        worker.prepared=passive
        subprocess.run=subprocess.Popen=socket.create_connection=os.system=forbidden
        with tempfile.TemporaryDirectory(prefix='grpo31-journal-capacity-v3-source-') as scratch:
            scratch=Path(scratch);plan=scratch/'epoch2.json';plan.write_text('{"epoch_index":2}')
            with contextlib.redirect_stdout(io.StringIO()) as stdout:
                sys.argv=['SOURCE_V3'];worker.main()
            require(not calls and not epochs and 'DEFAULT_OFF' in stdout.getvalue(),'Actual default-off CLI has no dispatch')
            sys.argv=['SOURCE_V3','--capacity','--manifest',str(scratch/'manifest.json'),'--output',str(scratch/'capacity')]
            worker.main()
            require(calls[-1]['kind']=='capacity' and calls[-1]['capacity'] is True and epochs==[2],
                'Actual original capacity argparse branch uses prepared2 and original capacity=True')
            sys.argv=['SOURCE_V3','--run','--plan',str(plan),'--output',str(scratch/'episode')];worker.main()
            require([item['kind'] for item in calls]==['capacity','run'] and epochs==[2,2],
                'Actual original run argparse branch still uses plan epoch2')
            for flags in (['--capacity'],['--run'],['--capacity','--manifest',str(scratch/'manifest.json')]):
                sys.argv=['SOURCE_V3',*flags]
                try:worker.main()
                except ValueError as exc:negatives.append({'flags':flags,'error':str(exc)})
                else:raise ValueError('Original missing path guard accepted')
            wrong=scratch/'epoch0.json';wrong.write_text('{"epoch_index":0}')
            sys.argv=['SOURCE_V3','--run','--plan',str(wrong),'--output',str(scratch/'wrong')]
            try:worker.main()
            except ValueError as exc:negatives.append({'flags':['--run','epoch0'],'error':str(exc)})
            else:raise ValueError('Actual run epoch0 route accepted')
            for name,fn in [('process',lambda:subprocess.run(['true'])),('socket',lambda:socket.create_connection(('127.0.0.1',8081))),
                ('framework',lambda:builtins.__import__('torch'))]:
                try:fn()
                except ValueError as exc:negatives.append({'tripwire':name,'error':str(exc)})
                else:raise ValueError('Source-only negative tripwire did not reject')
    finally:
        worker.prepared=real_prepared;sys.argv=saved_argv
        subprocess.run,subprocess.Popen,socket.create_connection,os.system=old_run,old_popen,old_connect,old_system
    return {'actual_default_off_capacity_and_run_argparse_pass':True,'capacity_epoch_only_change':{'before':0,'after':2},
        'episode_epoch_restriction_preserved':[0,1,3,4,5],'passive_calls':calls,'passive_epochs':epochs,
        'negatives':negatives,'actual_GPU_HTTP_service_process_model_framework_calls':0}

def cpu_route_proof():
    results=[]
    for mode in ('audit','chunk','join'):
        prep=H/(PREFIX+'-readout-'+mode+'-preparation-v3.json');held=read(prep)
        links={key:{'path':'/INERT-V3-SOURCE/'+key,'sha256':'1'*64} for key in ('root_source_admission','GPU_manifest','GPU_admitted_plan')}
        spec=dict(held,default_off=False,dispatch_admitted=True,**links)
        if mode in ('chunk','join'):spec.update(observer_audit={'path':'/INERT-V3-SOURCE/audit','sha256':'2'*64},attempt_index=2)
        if mode=='chunk':spec.update(call_start=0,call_count=8)
        if mode=='join':spec['CURRENT_chunks']=[{'path':'/INERT-V3-SOURCE/chunk','sha256':'3'*64}]
        evidence=[value for key,value in spec.items() if key in ('root_source_admission','GPU_manifest','GPU_admitted_plan','observer_audit')]
        if mode=='join':evidence+=spec['CURRENT_chunks']
        wanted={**held['source_sha256'],str(prep):sha(prep),**{item['path']:item['sha256'] for item in evidence}}
        spec['source_sha256']=wanted
        def inert_pinned(item):require(item in evidence,'Declared passive binding only');return {'source_fixture_only':True}
        def inert_sha(path):require(str(path) in wanted,'Declared metadata pin only');return wanted[str(path)]
        fn=reader.admission
        admit=FunctionType(fn.__code__,dict(fn.__globals__,pinned=inert_pinned,sha=inert_sha),fn.__name__,fn.__defaults__,fn.__closure__)
        actual=reader.actual_path(spec,mode,2);admit(spec,actual,mode,2)
        negative=[]
        for name,bad,path in [('wrong_route',spec,actual.with_name('WRONG.json')),('default_off',dict(spec,default_off=True),actual),
            ('density_change',dict(spec,original_density_limits={'mean_abs':.03,'max_abs':.10}),actual),('missing_source',dict(spec,source_sha256={}),actual)]:
            try:admit(bad,path,mode,2)
            except ValueError as exc:negative.append({'case':name,'error':str(exc)})
            else:raise ValueError('Original CPU protected gate accepted '+name)
        results.append({'mode':mode,'route':str(actual),'positive':True,'negatives':negative})
    return results

def main():
    began=time.monotonic()
    require(os.sched_getaffinity(0)=={44} and os.environ.get('CUDA_VISIBLE_DEVICES')=='','Root CPU44 source-only allocation')
    require(resource.getrlimit(resource.RLIMIT_AS)[0]<=768*2**20,'Source proof AS<=768MiB')
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Source proof180s')));signal.alarm(180)
    old=read(H/(PREFIX+'-preparation-v2.json'));plan=copy.deepcopy(old)
    receipt=read(FAILED/'receipt.json');failure=read(FAILED/'worker/result.json')
    require(receipt['exit_code']==1 and failure['completed'] is False and not failure['attempt_results']
        and failure['episode_directory'] is None and failure['error']['type']=='CalledProcessError','Retain pre-capacity C1 without rollout credit')
    log=(FAILED/'log.txt').read_text()
    require('prepared(0)' not in log and "Only original earned-prefix2 pending epoch2" in log,'Actual local epoch route error retained')
    small_bytes=0;deferred=[]
    for path,digest in old['source_sha256'].items():
        size=Path(path).stat().st_size
        if size>64*2**20:deferred.append({'path':path,'sha256':digest,'bytes':size});continue
        require(sha(path)==digest,'Frozen small inherited source changed: '+path);small_bytes+=size
    files=[Path(worker.__file__),Path(service.__file__),Path(reader.__file__),Path(__file__).resolve()]
    additions=[*files,H/(PREFIX+'-root-admission-guide-v4.json'),H/(PREFIX+'-disk-counter-VRAM-scope-appendix-v1.json'),
        H/(PREFIX+'-preparation-v2.json'),H/(PREFIX+'-manifest-preparation-v2.json'),FAILED/'receipt.json',FAILED/'worker/result.json',FAILED/'log.txt']
    pins={**old['source_sha256'],**{str(path):sha(path) for path in additions}}
    runtime=read(H/'grpo31-TRAIN7-epoch2-action-journal-runtime-preparation-v2.json')
    original_runtime=copy.deepcopy(runtime);runtime['source_sha256']={**runtime['source_sha256'],**{str(path):sha(path) for path in additions}}
    require(all(runtime[key]==value for key,value in original_runtime.items() if key!='source_sha256'),'Every original runtime/counter/request contract unchanged')
    runtime_link=write(service.RUNTIME,runtime)
    templates={};inverse={};fresh=[]
    for name,role in [('acting','actor'),('summary','compactor')]:
        identity,port=service.IDENTITIES[role]
        actual=service.build(role,identity,port,False);original=service.prior.build(role,identity,port,False)
        restored=copy.deepcopy(actual)
        for key in ('train7_action_journal_admission','journal_artifact_budget'):restored.pop(key,None)
        for key in ('command','source_sha256'):restored[key]=original[key]
        restored['resource_request']['disk_output_quota_gib']=original['resource_request']['disk_output_quota_gib']
        require(restored==original,'Full original builder inverse outside reviewed journal source metadata')
        require(actual['actor_argv']==original['actor_argv'] and actual['resource_request']['disk_output_quota_gib']==(32 if name=='acting' else 16),
            'Original model argv and declared disk allowances unchanged')
        require(not Path(actual['resource_request']['artifact_root']).exists() and not Path(actual['private_TMP']).exists(),'Fresh service identity/TMP')
        templates[name]=write(H/(PREFIX+'-'+name+'-held-service-template-v3.json'),actual)
        inverse[name]={'full_original_builder_inverse':True,'model_argv_GPU_RAM_CPU_lifetime_unchanged':True}
        fresh.append({'role':name,'id':identity,'port':port,'artifact':actual['resource_request']['artifact_root'],'private_TMP':actual['private_TMP'],
            'artifact_and_TMP_absent':True})
    plan.update(worker=link(Path(worker.__file__)),service_templates=templates,episode_id='GRPO31TRAIN7JOURNALE2OCT09C',
        command=['/usr/bin/python3',str(Path(worker.__file__)),'--run','--plan',str(worker.ADMITTED),'--output','{output}'],
        prospective_readouts={mode:str(H/(PREFIX+'-readout-'+mode+'-preparation-v3.json')) for mode in ('audit','chunk','join')},
        journal_runtime_preparation=runtime_link)
    allowed={'worker','service_templates','episode_id','command','prospective_readouts','source_sha256','CPU_proof','journal_runtime_preparation','created_utc'}
    require(all(plan[key]==value for key,value in old.items() if key not in allowed),'Every protected original objective/prefix/lifetime/resource field exact')
    require(not (ROOT/'grpo_workstation_lab/experiments'/plan['episode_id']).exists(),'Fresh episode namespace')
    namespace=worker.prepared(2);gate=namespace['partial_gate'](plan)
    body=original_proof.source_prefix_proof(plan,namespace,list(range(5,26)))
    require(all(body['service_manifests'][name]==dict(read(templates[name]['path']),root_authorized_once=True) for name in templates),
        'Actual original execute sees both exact held v3 service builders')
    cli=cli_proof()
    require(not any(name in sys.modules for name in FORBIDDEN),'No framework imports')
    proof=write(H/(PREFIX+'-CPU-source-proof-v3.json'),{'schema':'TRAIN7_journal_capacity_only_route_source_proof_v3','status':'PASS',
        'failed_v2_receipt':link(FAILED/'receipt.json'),'failed_v2_phase':link(FAILED/'worker/result.json'),'failed_v2_log':link(FAILED/'log.txt'),
        'failed_v2_route_has_no_request_or_episode_or_reward_credit':True,'actual_CLI':cli,'original_earned_prefix_gate':gate,
        'actual_passive_original_execute_prefix':body,'service_builder_inverses':inverse,'fresh_services':fresh,
        'original_runtime_request_journal_math_body_unchanged':True,'original_service_builder_model_argv_lifetime_math_unchanged':True,
        'all_inherited_small_sources_verified_bytes':small_bytes,'large_source_hashes_deferred_to_bounded_root_queue_and_worker':deferred,
        'disk_counter_VRAM_scope_appendix':link(H/(PREFIX+'-disk-counter-VRAM-scope-appendix-v1.json')),
        'actual_recipe_quality_density_energy_speed_or_hardware_limit_admission':False,
        'CPU':{'affinity':[44],'AS_limit_bytes':resource.getrlimit(resource.RLIMIT_AS)[0],'seconds':time.monotonic()-began,
            'proc_status':{line.split(':')[0]:line.split(':')[1].strip() for line in Path('/proc/self/status').read_text().splitlines()
                if line.startswith(('VmHWM:','VmRSS:','VmPeak:','VmSize:'))},'GPU_service_model_framework_dispatch_calls':0,
            'original_builder_stat_header_witness_only_no_model_tensor_payload_read':True}})
    sources={**pins,**{item['path']:item['sha256'] for item in [runtime_link,proof,*templates.values()]}}
    plan.update(CPU_proof=proof,source_sha256=dict(sorted(sources.items())),created_utc=datetime.now(timezone.utc).isoformat())
    prep=write(worker.PREPARATION,plan)
    mf=read(H/(PREFIX+'-manifest-preparation-v2.json'))
    mf.update(label=reader.LABEL,command=plan['command'],source_sha256={**plan['source_sha256'],prep['path']:prep['sha256']},
        default_off=True,dispatch_admitted=False)
    manifest=write(H/(PREFIX+'-manifest-preparation-v3.json'),mf)
    cpus={}
    for mode in ('audit','chunk','join'):
        cpu=read(H/(PREFIX+'-readout-'+mode+'-preparation-v2.json'))
        cpu.update(reader=link(Path(reader.__file__)),CPU_proof=proof,GPU_exact_manifest_path=str(H/(PREFIX+'-manifest-admitted-v3.json')),
            GPU_exact_admitted_plan_path=str(worker.ADMITTED),source_sha256={**sources,prep['path']:prep['sha256'],manifest['path']:manifest['sha256']},
            command=['/usr/bin/python3',str(Path(reader.__file__)),'--run','--mode',mode,'--epoch','2','--plan','{root_earned_exact_admitted_plan}',
                '--output','{root_append_only_actual_output}'])
        cpus[mode]=write(H/(PREFIX+'-readout-'+mode+'-preparation-v3.json'),cpu)
    routes=write(H/(PREFIX+'-CPU-route-source-proof-v3.json'),{'schema':'TRAIN7_journal_v3_actual_CPU_admission_route_proof',
        'status':'PASS','results':cpu_route_proof(),'actual_GPU_or_quality_admission':False,'reader':link(Path(reader.__file__))})
    guide=read(H/(PREFIX+'-root-admission-guide-v4.json'))
    guide.update(schema='TRAIN7_original_epoch2_action_journal_capacity_route_root_admission_v5',GPU_preparation=prep,GPU_manifest_preparation=manifest,
        CPU_preparations=cpus,CPU_route_source_proof=routes,source_proof=proof,runtime=runtime_link,GPU_label=reader.LABEL,
        exact_GPU_admitted_path=str(worker.ADMITTED),exact_GPU_manifest_path=str(H/(PREFIX+'-manifest-admitted-v3.json')),
        previous_guide=link(H/(PREFIX+'-root-admission-guide-v4.json')),retained_v2_capacity_route_failure={'receipt':link(FAILED/'receipt.json'),
            'phase':link(FAILED/'worker/result.json'),'log':link(FAILED/'log.txt')},
        GPU_receipt={'path':str(reader.JOB/'receipt.json'),'sha256':None},complete_phase_result={'path':str(reader.JOB/'worker/result.json'),'sha256':None},
        exact_source_change='Original CLI capacity prepared(0) constant becomes prepared(2); episode prepared() restriction unchanged. Fresh C metadata routes only.',
        large_source_hashes_deferred_to_bounded_root_queue_and_worker=deferred,root_review_CPU_resource_bound={'CPU':44,'AS_GiB':3,'seconds':90},
        source_count_GPU_plan=len(plan['source_sha256']),source_count_GPU_manifest=len(mf['source_sha256']))
    guide['required_order'][0]='Root source/resource admission of the concrete held v3 GPU packet; no preparation dispatch.'
    guide_link=write(H/(PREFIX+'-root-admission-guide-v5.json'),guide)
    print(json.dumps({'guide':guide_link,'GPU_preparation':prep,'GPU_manifest_preparation':manifest,'source_proof':proof,'CPU_route_proof':routes,
        'CPU_preparations':cpus,'default_off':True,'dispatch_admitted':False,'seconds':time.monotonic()-began}))

if __name__=='__main__':main()
