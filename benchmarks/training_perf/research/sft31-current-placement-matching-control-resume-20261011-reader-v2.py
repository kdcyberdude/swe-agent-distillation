"""One exact pre-read path rejection recovery; the V1 failure remains immutable."""
import ast,builtins,hashlib,json,sys
from pathlib import Path
from types import ModuleType
H=Path(__file__).resolve().parent
PREFIX='sft31-current-placement-matching-control-resume-20261011-'
BASE=dict(path=str(H/(PREFIX+'reader-v1.py')),bytes=10407,sha256='819c12bae4e6434df8aa621066250c4c21e3a82059e25a10d7ec4cd238c0d9a4')
FAILURE1=dict(path=str(H/(PREFIX+'reader-failure-v1.json')),bytes=430,sha256='ded227b62577ced5953639ec649991f44aad8d8b482a060f2802eac103daa43b')
PERMIT1=dict(path=str(H/(PREFIX+'reader-root-review-v1.json')),bytes=6678,sha256='50a14e1a18bfbc1e82bd46a55c88989a48343267e341e8c217e98e11ed024c06')
RECOVERY_KEYS={'entry_preflight_failure','prior_root_runtime_review','entry_preflight_recovery_authorized'}
OLD_OUTPUTS=tuple(str(H/(PREFIX+'reader-'+name+'-v1.json')) for name in ('source-closure','runtime-closure','finite-gate','finite-closure'))
def require(ok,message):
    if not ok:raise ValueError(message)
def pinned_module():
    raw=Path(BASE['path']).read_bytes()
    require(len(raw)==BASE['bytes'] and hashlib.sha256(raw).hexdigest()==BASE['sha256'],'Exact frozen failed-entry V1 reader')
    value=ModuleType('private_frozen_matching_reader1');value.__file__=BASE['path'];exec(compile(raw,BASE['path'],'exec'),vars(value));return value
def entry_recovery(review,meta,base):
    require(type(review) is dict and base.REQUIRED_KEYS|RECOVERY_KEYS<=set(review),'Complete15 keys before any V2 recovery provider access')
    require(review['entry_preflight_failure']==FAILURE1 and review['prior_root_runtime_review']==PERMIT1
        and review['entry_preflight_recovery_authorized'] is True,'Only the exact retained pre-read entry failure is recoverable')
    base.root_review_contract(review,meta)
    failure=meta.pinned(FAILURE1);prior=meta.pinned(PERMIT1)
    require(failure['schema']=='matching_control_original6_reader_failure_v1' and failure['passed'] is False
        and failure['exception_type']=='ValueError' and failure['exception']=='One root-reviewed closure after released leases'
        and failure['retained_finite_gate'] is None and failure['GPU_calls']==0 and failure['qualification_promoted'] is False,
        'Exact V1 first-entry guard rejection, no retained finite gate; no generic failure recovery')
    require(prior['reader']==BASE and prior['source_review_passed'] is True and prior['root_authorized_after_C0'] is True
        and prior['leases_released'] is True and prior['exactly_one_finite_pass_authorized'] is True
        and prior['finite_payload_hard_bytes']==351104240 and prior['cost']==review['cost']
        and all(prior[key]==review[key] for key in ('GPU_AP','GPU_MF','GPU_source_admission','job_label','lease_provider','state_descriptor_provider','root_admission_helper')),
        'Original root permit and GPU/source/workload/cost identities unchanged')
    require(not any(Path(path).exists() for path in OLD_OUTPUTS),'Every old source/runtime/finite output must still be absent')
def routed_source(source,base):
    seams=[]
    for name,suffix in (('ROOT_REVIEW','root-review'),('SOURCE','source-closure'),('OUTPUT','runtime-closure'),('FINITE_GATE','finite-gate'),('FINITE','finite-closure')):
        before=next(line for line in source.splitlines() if line.startswith(name+' = H /'))
        seams.append((before,name+' = H / '+repr(PREFIX+'reader-'+suffix+'-v2.json')))
    return base.change(source,seams)
def load():
    base=pinned_module();base.__file__=str(Path(__file__).resolve())
    original=base.matching_source;base.matching_source=lambda source:routed_source(original(source),base)
    reader,provider=base.load();reader._matching_base=base;reader._provider_bytes+=BASE['bytes']
    reader._root_review_contract=lambda review,meta:entry_recovery(review,meta,base)
    return reader,provider
def failure_source(provider):
    base=pinned_module()
    return base.change(base.failure_source(provider),[('reader-finite-gate-v1.json','reader-finite-gate-v2.json'),
        ('matching_control_original6_reader_failure_v1','matching_control_original6_reader_failure_v2')])
def main():
    if '--run' not in sys.argv:print('{"default_off":true,"payload_bytes":0,"GPU_calls":0}');return
    reader,provider=load();namespace={**vars(provider),'load':lambda:reader,'FAILURE':H/(PREFIX+'reader-failure-v2.json')}
    exec(compile(failure_source(provider),__file__+':whole_retained_failure_wrapper_inverse','exec'),namespace);namespace['main']()
if __name__=='__main__':main()
