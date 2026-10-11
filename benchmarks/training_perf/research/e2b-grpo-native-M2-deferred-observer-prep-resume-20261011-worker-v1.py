"""Whole original M2 lifecycle inverse; passive serial/concurrent native cohort."""
import ast
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from types import ModuleType

HERE=Path(__file__).resolve().parent
PREFIX='e2b-grpo-native-M2-deferred-observer-prep-resume-20261011-'
OLD=HERE/'e2b-grpo-original-K6-native-M2-prep-resume-20261011-worker-v1.py'
OLD_SHA='78f699a6f9e5e8ed007f4b9685e744d4a2a409bae98b6c5a58b71b35fcff31e4'

def require(ok,message):
    if not ok:raise ValueError(message)

def schedule(plan,http,bodies):
    require(plan['request_schedule'] in ('serial','concurrent'),'Explicit separately admitted schedule cohort')
    if plan['request_schedule']=='serial':return [http('/v1/chat/completions',body,60) for body in bodies]
    with ThreadPoolExecutor(max_workers=2) as executor:
        tasks=[executor.submit(http,'/v1/chat/completions',body,60) for body in bodies]
        return [task.result(timeout=65) for task in tasks]

def source():
    raw=OLD.read_bytes();require(hashlib.sha256(raw).hexdigest()==OLD_SHA,'Exact frozen native M2 lifecycle')
    before=raw.decode();changed=before
    serial="""        with ThreadPoolExecutor(max_workers=2) as executor:
            futures=[executor.submit(http,'/v1/chat/completions',body,60) for body in originals]
            returned=[future.result(timeout=65) for future in futures]"""
    seams=[("PREFIX = 'e2b-grpo-original-K6-native-M2-prep-resume-20261011-'","PREFIX = '"+PREFIX+"'"),
        (serial,"        returned=_schedule(plan,http,originals)"),
        ("schema='e2b_original_K6_native_M2_request_readout_v1'","schema='e2b_original_K6_native_M2_passive_request_readout_v1',request_schedule=plan['request_schedule'],diagnostic_prerequisite=plan['diagnostic_prerequisite']"),
        ("require(decision['native_M2_progress_screen_passed'], 'Actual simultaneous committed decode rows0/1 required')",
         "require(decision['two_original_requests_completed'] and (decision['native_M2_progress_screen_passed'] if plan['request_schedule']=='concurrent' else not decision['actual_simultaneous_committed_decode']), 'Exact passive schedule geometry')"),
        ("boot=owner.current_gate(plan,prep,ref)","boot=owner.current_gate(plan,prep,ref)\n    require(plan['observer_mode']==prep['observer_mode']=='passive_host_metadata' and plan['request_schedule'] in ('serial','concurrent'), 'Exact separately admitted passive cohort')\n    require(plan['diagnostic_prerequisite']==owner.metadata(plan['current_root_authority'])['native_M2_diagnostic_prerequisite'], 'Exact root admitted diagnostic ref')\n    diagnostic=owner.metadata(plan['diagnostic_prerequisite'])\n    controller().diagnostic_gate(diagnostic,plan['diagnostic_prerequisite'],owner.metadata(diagnostic['request_readout']))")]
    for a,b in seams:
        require(changed.count(a)==1,'One passive lifecycle seam');changed=changed.replace(a,b,1)
    restored=changed
    for a,b in reversed(seams):restored=restored.replace(b,a,1)
    require(restored==before,'Whole native M2 inverse; native math/header/lease/owner/resource/cleanup untouched')
    return changed,before,seams

def namespace():
    code,_,_=source();namespace=dict(__name__='_private_passive_native_M2',__file__=str(Path(__file__).resolve()),_schedule=schedule)
    exec(compile(code,str(OLD)+':passive_host_metadata_exact_inverse','exec'),namespace);return namespace

if __name__=='__main__':namespace()['main']()
