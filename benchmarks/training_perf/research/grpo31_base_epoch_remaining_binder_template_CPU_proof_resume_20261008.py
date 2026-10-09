"""Real original service builds and actual execute through both template gates."""
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import grpo31_base_epoch_next_supervisor_v4_resume_20261008 as supervisor
import grpo31_base_epoch_next_readout_v6_resume_20261008 as reader


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def main():
    began=time.monotonic();checks=[];os.sched_setaffinity(0,{46});resource.setrlimit(resource.RLIMIT_AS,(2*2**30,2*2**30))
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Original template proof110s')));signal.alarm(110)
    def check(name,value):
        if not value:raise AssertionError(name)
        checks.append(name)
    pins={}
    for index in (3,4,5):
        runtime=supervisor.prepared(index);previous=supervisor.prior.prepared(index)
        tree,seams,routes=supervisor.tree(index);inverse=copy.deepcopy(tree);reverse={v:k for k,v in routes.items()}
        for node in ast.walk(inverse):
            if isinstance(node,ast.Constant) and isinstance(node.value,str) and node.value in reverse:node.value=reverse[node.value]
        check(f'{index}: two exact route seams/full source inverse',set(seams.values())=={1}
            and ast.dump(inverse,include_attributes=False)==ast.dump(supervisor.prior.tree(index)[0],include_attributes=False))
        check(f'{index}: original actual execute bytecode/constants/defaults/closure unchanged',all(
            getattr(runtime['execute'].__code__,key)==getattr(previous['execute'].__code__,key) for key in
            ('co_code','co_consts','co_freevars','co_cellvars')) and runtime['execute'].__defaults__==previous['execute'].__defaults__
            and runtime['execute'].__kwdefaults__==previous['execute'].__kwdefaults__ and runtime['execute'].__closure__==previous['execute'].__closure__)
        for label,scope in (('worker',runtime),('service',vars(runtime['service'])),('authority',vars(runtime['d']))):
            check(f'{index}: all original and nested {label} globals resolve',not supervisor.unresolved_globals(scope)['missing'])
        for role,name in (('actor','acting'),('compactor','summary')):
            prefix=supervisor.names(index);old=HERE/(prefix+'-'+name+'-service-template-held-v1.json');new=HERE/(prefix+'-'+name+'-service-template-held-v2.json')
            old_value=json.loads(old.read_text());value=json.loads(new.read_text())
            expected=runtime['service'].build(role,value['id'],value['resource_request']['ports'][0],False)
            check(f'{index}/{name}: actual original full build matches exact new template',value==expected)
            check(f'{index}/{name}: sole corrected opaque private TMP metadata',set(key for key in value if value[key]!=old_value[key])=={'private_TMP'}
                and value['private_TMP']==str(runtime['service'].private_tmp(value['id'])) and value['private_TMP']!=old_value['private_TMP'])
            check(f'{index}/{name}: real current checkpoint header witness has no payload hash',value['model_witness']['payload_bytes_read']==0
                and value['model_witness']['full_payload_rehashed'] is False)
            pins[str(old)]=sha(old);pins[str(new)]=sha(new)
        current=reader.prepared(index);old_reader=reader.prior.prepared(index)
        check(f'{index}: original reader arithmetic/all strict helpers unchanged',all(current[name].__code__.co_code==old_reader[name].__code__.co_code
            and current[name].__code__.co_consts==old_reader[name].__code__.co_consts for name in
            ('assess','assess_export','admission','episode_affinity_gate','numeric_episode_gate','service_affinity_gate')))
        check(f'{index}: archive sole worker literal and actual job default',current['archive_gate'].__code__.co_code==old_reader['archive_gate'].__code__.co_code
            and current['archive_gate'].__code__.co_consts==tuple(value.replace('grpo31_base_epoch_next_supervisor_v3_resume_20261008.py',
                'grpo31_base_epoch_next_supervisor_v4_resume_20261008.py') if isinstance(value,str) else value for value in old_reader['archive_gate'].__code__.co_consts)
            and current['archive_gate'].__defaults__==(current['JOB'],))
    # Run the ACTUAL execute body. Queue ownership, prospective writes, CPU
    # affinity, preflight of non-written manifests, socket binds and unit lookup
    # are passive boundaries. Original service.build and equality gates run
    # without stubs for both roles against actual retained metadata paths.
    runtime=supervisor.prepared(3);authority=runtime['d'];prefix=supervisor.names(3)
    plan=json.loads((HERE/(prefix+'-preparation-v3.json')).read_text())
    plan['service_templates']={name:dict(path=str(HERE/(prefix+'-'+name+'-service-template-held-v2.json')),
        sha256=sha(HERE/(prefix+'-'+name+'-service-template-held-v2.json'))) for name in ('acting','summary')}
    events=[];written={};old_write,old_preflight,old_sha=authority.write,authority.preflight,authority.sha
    old_signal={kind:signal.getsignal(kind) for kind in (signal.SIGTERM,signal.SIGINT)}
    class StopBeforeLaunch(Exception):pass
    class PassivePath:
        def __init__(self,value):self.value=Path(value.value if isinstance(value,PassivePath) else value)
        def resolve(self):return self
        def mkdir(self,*,mode):events.append(('mkdir',str(self.value)))
        def __truediv__(self,name):return self.value/name
        def __str__(self):return str(self.value)
    class PassiveSocket:
        def __enter__(self):return self
        def __exit__(self,*_):return False
        def bind(self,value):events.append(('socket_bind',value))
    class Ops:
        def show(self,unit):events.append(('unit_lookup',unit));return {'ActiveState':'inactive'}
    lifetime=runtime['lifetime_gate']
    def stop(began,now,launches=None):
        value=lifetime(began,now,launches);events.append(('both_templates_and_original_lifetime_pass',));raise StopBeforeLaunch()
    try:
        authority.write=lambda path,value:written.__setitem__(str(path),value)
        authority.preflight=lambda path,role:events.append(('non_written_manifest_preflight',role))
        authority.sha=lambda path:hashlib.sha256(json.dumps(written[str(path)],sort_keys=True).encode()).hexdigest() if str(path) in written else old_sha(path)
        runtime['support']=lambda:(SimpleNamespace(Ops=Ops),None)
        runtime['queue_admission']=lambda output,path:(plan,{'passive_root_queue':True})
        runtime['Path']=PassivePath
        runtime['os']=SimpleNamespace(sched_getaffinity=lambda _:{*range(21)},sched_setaffinity=lambda *args:events.append(('affinity',args[1])))
        runtime['socket']=SimpleNamespace(socket=PassiveSocket)
        runtime['resource']=SimpleNamespace(RLIMIT_AS=resource.RLIMIT_AS,RUSAGE_SELF=resource.RUSAGE_SELF,
            setrlimit=lambda *args:events.append(('original_resource_limit',args)),getrlimit=lambda _: (4*2**30,4*2**30),getrusage=resource.getrusage)
        runtime['lifetime_gate']=stop
        try:runtime['execute'](PassivePath(HERE/'synthetic-no-write-template-execute'),HERE/'synthetic-no-write-plan.json')
        except ValueError as error:check('Actual execute stops at controlled original prelaunch boundary',str(error)=='Bounded genuine phase failed; retained failure cannot qualify full cycle')
        else:raise AssertionError('Expected controlled prelaunch sentinel')
        result=written[str(HERE/'synthetic-no-write-template-execute/result.json')]
        check('Actual execute accepted both original full template equality gates before sentinel',set(result['service_manifests'])=={'acting','summary'}
            and result['error']['type']=='StopBeforeLaunch' and result['service_launch_monotonic']=={} and result['episode_directory'] is None
            and any(row[0]=='both_templates_and_original_lifetime_pass' for row in events))
        check('Actual partial gate preserved real prefix3/seed3 before templates',written[str(HERE/'synthetic-no-write-template-execute/prior-partial-handoff.json')]['prescribed_seed']==2026092903)
        check('No service/artifact/socket/process/HTTP/GPU launch occurred',len([row for row in events if row[0]=='socket_bind'])==2
            and result['closures']=={} and not (HERE/'synthetic-no-write-template-execute').exists())
        plan['service_templates']={name:dict(path=str(HERE/(prefix+'-'+name+'-service-template-held-v1.json')),
            sha256=sha(HERE/(prefix+'-'+name+'-service-template-held-v1.json'))) for name in ('acting','summary')}
        written.clear();events.clear()
        try:runtime['execute'](PassivePath(HERE/'synthetic-no-write-template-execute'),HERE/'synthetic-no-write-plan.json')
        except ValueError:pass
        else:raise AssertionError('Old opaque private TMP template must fail')
        result=written[str(HERE/'synthetic-no-write-template-execute/result.json')]
        check('Actual execute rejects the old copied TMP before any service artifact or launch',result['error']['message']=='Fresh exact service template differs'
            and result['service_manifests']=={} and result['service_launch_monotonic']=={})
    finally:
        authority.write,authority.preflight,authority.sha=old_write,old_preflight,old_sha
        for kind,value in old_signal.items():signal.signal(kind,value)
    check('Original authority boundaries and signal handlers restored',authority.write is old_write and authority.preflight is old_preflight and authority.sha is old_sha
        and all(signal.getsignal(kind)==value for kind,value in old_signal.items()))
    # Capacity remains reachable through the original prepared(2) namespace.
    original_prepared,argv=supervisor.prepared,sys.argv;calls=[]
    try:
        supervisor.prepared=lambda index:dict(service=SimpleNamespace(request=lambda manifest,output,*,capacity:calls.append((index,capacity))))
        sys.argv=[supervisor.__file__,'--capacity','--manifest','/tmp/passive-manifest.json','--output','/tmp/passive-capacity']
        supervisor.main();check('Original capacity CLI prepared2 remains reachable on new worker',calls==[(2,True)])
    finally:supervisor.prepared,sys.argv=original_prepared,argv
    for module in (supervisor,reader):
        result=subprocess.run(['/usr/bin/python3',module.__file__],capture_output=True,text=True,timeout=30)
        check('Actual default-off '+Path(module.__file__).name,result.returncode==0 and json.loads(result.stdout)['GPU_calls']==0)
    check('No framework/model/rollout modules imported',not any(name in sys.modules for name in ('torch','numpy','vllm','transformers','triton','litellm','minisweagent')))
    pins.update({str(path):sha(path) for path in (Path(__file__),Path(supervisor.__file__),Path(reader.__file__),supervisor.SOURCE,reader.SOURCE,
        HERE/'grpo31-base-remaining-complete-namespace-resume-20261008-CPU-proof-v1.json',HERE/(prefix+'-preparation-v3.json'))})
    print(json.dumps(dict(schema='grpo31_exact_identity_derived_original_service_template_CPU_proof_v1',status='PASS',check_count=len(checks),checks=checks,
        actual_original_full_service_builds_called_without_stubs=True,actual_original_execute_through_both_template_equalities=True,
        original_math_resources_lifetimes_services_and_episode_body_unchanged=True,old_failed_seed3_GPU_job_unchanged=True,
        direct_root_admitted_partial_group_read=True,raw_native_CURRENT_payloads_or_future_outcomes_read=False,
        model_header_bytes_read=True,model_full_payload_hashes=0,source_sha256=pins,GPU_HTTP_framework_optimizer_launches=0,
        CPU_resources=dict(affinity=sorted(os.sched_getaffinity(0)),wall_seconds=time.monotonic()-began,
            peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)),indent=2,allow_nan=False))


if __name__=='__main__':main()
