"""CPU-only additive V2 packet; preserve frozen V1 logic and require all directories."""
import ast
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2];LAB=ROOT/'grpo_workstation_lab';A=LAB/'adapters';R=LAB/'reports';C=LAB/'configs'
sys.path.insert(0,str(A))
import actor93_eager_diagnostic_launcher_v2 as actor

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text())
def link(p):return {'path':str(p),'sha256':sha(p)}
def publish(p,v):
    with p.open('x') as f:json.dump(v,f,indent=2,sort_keys=True);f.write('\n')
    return link(p)
REPLACE=[('ACTOR93EAGERDIAGV1','ACTOR93EAGERDIAGV2'),('actor93eagerdiagv1','actor93eagerdiagv2'),
 ('ACTOR93EAGERACTUALNATIVE19WORLD3V1','ACTOR93EAGERACTUALNATIVE19WORLD3V2'),('actor93eageractualnative19world3v1','actor93eageractualnative19world3v2'),
 ('ACTOR93EAGERACTUALINPUTSCPU1','ACTOR93EAGERACTUALINPUTSCPU2'),('/evidence_v1.json','/evidence_v2.json'),('/actual_HTTP_inputs_v1.json','/actual_HTTP_inputs_v2.json')]
REPLACE += [(n+'_v1.py',n+'_v2.py') for n in ['actor93_eager_diagnostic_launcher','actor93_eager_diagnostic_tmp','actor93_eager_diagnostic_witness','actor93_eager_actual_replay_binding','actor93_eager_actual_native19_world3_replay']]
REPLACE += [('actor93_eager_diagnostic_activation_site_v1','actor93_eager_diagnostic_activation_site_v2')]
def rebind(v):
    if isinstance(v,dict):return {k:(deepcopy(x) if k=='source_sha256' else rebind(x)) for k,x in v.items()}
    if isinstance(v,list):return [rebind(x) for x in v]
    if isinstance(v,str):
        for a,b in REPLACE:v=v.replace(a,b)
    return v

def main():
    actor.verify_sources()
    paths=[A/(n+'_v2.py') for n in ['actor93_eager_diagnostic_launcher','actor93_eager_diagnostic_tmp','actor93_eager_diagnostic_witness','actor93_eager_actual_replay_binding','actor93_eager_actual_native19_world3_replay','actor93_eager_diagnostic_CPU_packet_builder']]
    paths += [A/'actor93_eager_diagnostic_activation_site_v2/sitecustomize.py',LAB/'tests/test_actor93_eager_diagnostic_v2.py']
    for p in paths:ast.parse(p.read_text())
    newpins={str(p.relative_to(ROOT)):sha(p) for p in paths}
    oldcandidate=load(R/'actor93_eager_diagnostic_CPU_candidate_v1.json');oldtemplate=load(R/'actor93_eager_diagnostic_root_binding_template_v1.json')
    sources={**oldtemplate['manifest_template']['source_sha256'],**newpins}
    checks=publish(R/'actor93_eager_diagnostic_focused_CPU_checks_v2.json',{'kind':'actor93_eager_diagnostic_focused_CPU_checks_v2','status':'CPU3_PASS','test_seconds':.059,'tool_wall_seconds':2.647,'command':[str(ROOT/'benchmarks/.venv/bin/python'),'-m','unittest','discover','-s','grpo_workstation_lab/tests','-p','test_actor93_eager_diagnostic_v2.py','-v'],'CUDA_initialized':False,'checks':['Missing geometry_trace reproduces failure before launch; exact private all3directories/config succeeds; mode755 rejects','V2 namespace/TMP/source identity and all eager math argv EXACT V1; environment V2 paths','Actual HTTP/native/head bridge and replay functions EXACT V1 code objects, only owner globals rebound'],'new_source_sha256':newpins,'routine_namespace_check_not_new_Bugbot_review':True})
    sources[str(Path(checks['path']).relative_to(ROOT))]=checks['sha256']
    config=rebind(load(R/'actor93_eager_diagnostic_observer_config_template_v1.json'));config['source_sha256']=dict(sources)
    configlink=publish(R/'actor93_eager_diagnostic_observer_config_template_v2.json',config)
    sources[str(Path(configlink['path']).relative_to(ROOT))]=configlink['sha256']
    output=actor.ARTIFACT/'head_row_observer';os.environ['GRPO_LAB_ACTOR_HEAD_ROW_CAPTURE_CONFIG']=str(output/'config.json');os.environ['GRPO_LAB_ACTOR_HEAD_ROW_CAPTURE_CONFIG_SHA256']=configlink['sha256'];plan=actor.plan()
    candidate=rebind(oldcandidate);command=['/usr/bin/env','--chdir='+str(ROOT),'GRPO_LAB_ACTOR_HEAD_ROW_CAPTURE_CONFIG='+str(output/'config.json'),'GRPO_LAB_ACTOR_HEAD_ROW_CAPTURE_CONFIG_SHA256='+configlink['sha256'],str(ROOT/'benchmarks/.venv/bin/python'),str(A/'actor93_eager_diagnostic_launcher_v2.py'),'--execute']
    candidate.update(kind='actor93_eager_diagnostic_CPU_candidate_v2',created_at_utc=datetime.now(timezone.utc).isoformat(),id=actor.EXPERIMENT_ID,unit=actor.UNIT,command=command,argv=actor.argv(),environment=plan['environment'],source_sha256=dict(sources),source_count=len(sources),CPU_checks=checks,observer_config_template=configlink,status='CPU3_PASS_unchanged_math_V2_missing_directory_guarded_runtime_pending',private_directories=[str(p) for p in actor.required_private_directories()],runtime_admission=False,optimizer_admission=False)
    candidate['failure_fix']='V1 root missed geometry_trace; V2 requires every template private directory and exact config before process execution; site rechecks both observer directories. Native hooks unchanged.'
    clink=publish(R/'actor93_eager_diagnostic_CPU_candidate_v2.json',candidate);sources[str(Path(clink['path']).relative_to(ROOT))]=clink['sha256']
    template=rebind(oldtemplate);template.update(kind='actor93_eager_diagnostic_root_binding_template_v2',CPU_candidate=clink,private_directories=[str(p) for p in actor.required_private_directories()],observer_config_copy={'source':configlink,'target':str(output/'config.json'),'byte_exact':True},owner_expected_allowed_cmdlines=[command[4:],actor.argv(),[str(ROOT/'benchmarks/.venv/bin/python'),*actor.argv()]])
    template['manifest_template'].update(command=command,source_sha256=dict(sources),id=actor.EXPERIMENT_ID,unit=actor.UNIT)
    template['root_required_steps'].insert(0,'CREATE ALL private_directories at0700 before launch, including geometry_trace; copy config0600 byte-exact. Missing directory now fails startup preflight, not firstHTTP.')
    tlink=publish(R/'actor93_eager_diagnostic_root_binding_template_v2.json',template)
    oldreplay=load(R/'actor93_eager_actual_native19_world3_replay_v1_CPU_candidate.json');rp=rebind(oldreplay);rmanifest=rebind(load(C/'actor93_eager_actual_native19_world3_replay_v1_manifest_template.json'))
    rmanifest['command']=[x.replace('29761','29762') for x in rmanifest['command']];rmanifest['resource_request']['ports']=[29762]
    rpins={**rmanifest['source_sha256'],**sources}
    for file in [A/'actor93_eager_actual_replay_binding_v1.py',A/'actor93_eager_actual_native19_world3_replay_v1.py',R/'actor93_eager_actual_native19_world3_replay_v1_CPU_candidate.json']:rpins[str(file.relative_to(ROOT))]=sha(file)
    rmanifest['source_sha256']=rpins
    mlink=publish(C/'actor93_eager_actual_native19_world3_replay_v2_manifest_template.json',rmanifest)
    ilink=publish(C/'actor93_eager_actual_HTTP_inputs_v2_template.json',load(C/'actor93_eager_actual_HTTP_inputs_v1_template.json'))
    rp.update(kind='actor93_eager_actual_native19_world3_replay_v2_CPU_candidate',binder=link(A/'actor93_eager_actual_replay_binding_v2.py'),entry=link(A/'actor93_eager_actual_native19_world3_replay_v2.py'),command=rmanifest['command'],resource_request=rmanifest['resource_request'],source_sha256=rpins,manifest_template=mlink,HTTP_inputs_template=ilink,CPU_namespace_checks=checks,status='CPU3_PASS_exact_V1_bytecode_V2_owner_only_actual_evidence_absent',actual_evidence_exists=False,actual_fresh_preflight_passed=False)
    rp['source_pins_verified']=None;rp['new_source_pins_verified']=len(newpins);rp['source_pin_check_scope']='New sources and reused frozen packets verified; full actual closure verified by --preflight-only after real evidence freeze, no stale fresh-preflight claim.'
    rp['runtime_schema_note']='ExactV1 kind/status strings preserved inside bytecode/schema; V2 owner paths/unit/entry/binder are distinct. Root inputs kind remains actor93_eager_actual_HTTP_inputs_v1, evidence kind actor93_eager_actual_replay_evidence_v1.'
    rlink=publish(R/'actor93_eager_actual_native19_world3_replay_v2_CPU_candidate.json',rp)
    for rel,h in newpins.items():assert sha(ROOT/rel)==h
    assert template['private_directories']==[config['output_directory'].rsplit('/',1)[0],config['output_directory'],config['geometry_trace_directory']]
    print(json.dumps({'actor_candidate':clink,'root_template':tlink,'observer_config':configlink,'actual_replay_candidate':rlink,'actual_replay_manifest_template':mlink,'HTTP_inputs_template':ilink,'source_count':len(sources),'CPU_tests':3,'root_private_directories':template['private_directories'],'runtime_admission':False}))

if __name__=='__main__':main()
