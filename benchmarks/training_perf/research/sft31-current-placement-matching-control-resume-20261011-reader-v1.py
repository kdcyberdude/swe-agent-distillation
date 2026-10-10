"""Held fresh matching-control original-six reader; original assignment unchanged."""
import ast,builtins,hashlib,sys
from pathlib import Path
from types import ModuleType
H=Path(__file__).resolve().parent
PREFIX='sft31-current-placement-matching-control-resume-20261011-'
READY='sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-ready-fix-'
TP='sft31-current-ten-minute-sustained-resume-20261010-'
BASE=H/(READY+'actual-reader-v4.py')
BASE_SHA='d986d2c456642c0efd74b9a38c626009a1417ad2ecae80ebe721275afd3e3447'
WORKER_SHA='76a6f1224a7a19efd13ad6ab3af26975a3ae57111a58ea2eb3faaf4af125ee8b'
CONTROLLER_SHA='aa8f1c44cb3d3d8979f653c558fe96dd1dc7bfcde184c3c7502650b5119bd0a6'
PREP=dict(path=str(H/(PREFIX+'prepare-integration-v1.json')),bytes=201104,sha256='8b7462da016a4ab783c594bf9f91edcb843283bf72fddecfb1d1cbc6fa5f605e')
PRIOR_PREP=dict(path=str(H/(READY+'prepare-integration-v4.json')),bytes=196782,sha256='45448ec94c84e1c4bd9358da57d144bca1076ebcf15602910c6e7013967df320')
LEASE=dict(path=str(H/'sft31-current-raw-resident-original6-training-readout-resume-20261009-reader-v1.py'),bytes=25120,sha256='3abb16c149a6959de6c1d02ffb2cc0bbbb4442a527798b4a6ed0a07756cba181')
STATE=dict(path=str(H/'sft31-current-GPU-accum-original6-resume-20261010-runtime-reader-v1.py'),bytes=24635,sha256='9c4edcecd3103ff670f43fad603aac11991601f8dadddca2f1d92be3ff162a59')
ROOT_HELPER=dict(path=str(H/(PREFIX+'admission-helper-preparation-v1.py')),bytes=5447,sha256='a3e0c281adcc1d21637cc3945ed920881a183df3e423de12c7e2691698be6ddb')
GPU_AP=dict(path=str(H/(PREFIX+'admitted-integration-v1.json')),bytes=336305,sha256='cbaba01db79fe1960ce1771710d8130499a65b5dfa28a1a12b4514100f1f429d')
GPU_MF=dict(path=str(H/(PREFIX+'queue-manifest-integration-v1.json')),bytes=132179,sha256='e36d6ff0335bb7e867b95db0be938082209a2be7c12936bdb830486190b25032')
ROOT_SOURCE=dict(path=str(H/(PREFIX+'root-source-review-v1.json')),bytes=137201,sha256='f3ce101d6b200937cf98aca287ff4c8f542435bff7ed9c6ab8d08a3850688494')
GPU_SOURCE_ADMISSION=dict(path=str(H/(PREFIX+'root-actual-admission-v1.json')),bytes=2077,sha256='317b92ddfad265c69127a90b099ba2428c07d63cb281ae7000771a950725e9a5')
REQUIRED_KEYS={'GPU_AP','GPU_MF','GPU_source_admission','source_review_passed','root_authorized_after_C0','leases_released','cost','job_label','reader','lease_provider','state_descriptor_provider','root_admission_helper'}
ORIGINAL_TRAINING_SHA='c1f300403fc648ef63862db5c3a912d5adffbf1912a718d119b4ae07a65e499e'
def require(ok,message):
    if not ok:raise ValueError(message)
def change(source,seams):
    changed=source
    for before,after in seams:
        require(changed.count(before)==1,'One exact matching reader seam: '+before[:80]);changed=changed.replace(before,after,1)
    inverse=changed
    for before,after in reversed(seams):
        require(inverse.count(after)==1,'One exact matching reader inverse');inverse=inverse.replace(after,before,1)
    require(inverse==source,'Whole frozen ReadyV4 reader inverse');ast.parse(changed)
    return changed
def prepared_workload(meta):
    prior=meta.read(Path(PRIOR_PREP['path']),{'sha256':PRIOR_PREP['sha256']});current=meta.pinned(PREP)
    allowed={'schema','prepared_utc','job_label','source_check','source_preparation_verification','source_sha256','root_binding','held_commands','future_queue_schema','hold_reason'}
    require(set(current)==set(prior) and all(current[key]==value for key,value in prior.items() if key not in allowed),
        'Fresh identity only: original assignment/math/corpus/initializer/checkpoint/Adam/UUID/caps exact')
    require(current['source_check']['executed_training_source_sha256']==ORIGINAL_TRAINING_SHA,'Original uninstrumented training body c1f300')
    match=current['root_binding']['matching_control']
    require(match['assignment']=='original' and match['unprofiled'] and not match['cache_enabled'] and not match['backward_prefetch_enabled']
        and match['productive_updates']==6 and match['productive_batch_indices']==list(range(6)) and match['all_qualification_held'],
        'Exact default-off original-assignment unprofiled matching control')
    return current
def root_review_contract(review,meta):
    require(type(review) is dict and REQUIRED_KEYS<=set(review),'Complete12 root keys before actual matching phases')
    require(review['GPU_AP']==GPU_AP and review['GPU_MF']==GPU_MF and review['GPU_source_admission']==GPU_SOURCE_ADMISSION,'Exact admitted MC AP/MF/source receipt')
    require(review['job_label']=='sft31_current_placement_matching_control_original6_resume_20261011_v1','Exact fresh matching-control job label')
    for key,pin in (('lease_provider',LEASE),('state_descriptor_provider',STATE),('root_admission_helper',ROOT_HELPER)):
        require(review[key]==pin,'Exact inherited/current provider '+key)
    meta.pinned(LEASE);meta.pinned(STATE);meta.pinned(ROOT_HELPER)
def source_admission_gate(meta,review,plan,manifest,root_source):
    current=prepared_workload(meta);admission=meta.pinned(GPU_SOURCE_ADMISSION)
    require(admission['passed'] and admission['AP']==GPU_AP and admission['MF']==GPU_MF and admission['review']==ROOT_SOURCE
        and admission['mode']=='integration' and admission['actual_productive_updates_required']==6
        and admission['source_files']==len(plan['source_sha256'])==611,'Exact actual MC source admission/count')
    require(root_source['admission_helper']==review['root_admission_helper'] and root_source['matching_control']==current['root_binding']['matching_control'],
        'Actual helper and held fresh matching-control metadata')
    require(plan['source_check']['executed_training_source_sha256']==ORIGINAL_TRAINING_SHA,'Actual original c1f300 training body')
    for path,digest in current['source_sha256'].items():
        require(manifest['source_sha256'][path]==plan['source_sha256'][path]==root_source['reviewed_source_sha256'][path]==digest,'Every current imported/provider source closed')
def matching_source(source):
    seams=[('sft31_current_P2P_fused_pack_integration_ready_fix_resume_20261010_v4','sft31_current_placement_matching_control_original6_resume_20261011_v1'),
        ("TP + 'runtime-reader-v4.py': '362fb5fdba6074ad6e91e2a3f795f28198311b21a2c57a2a3fab5dc25310dbe9'","TP + 'runtime-reader-v5.py': 'cad06fa5a794eece013851ed2bbaa080b34f7b4267c359cdee45ce8089883a58'"),
        ("original = pinned_source(TP + 'runtime-reader-v4.py')","original = pinned_source(TP + 'runtime-reader-v5.py')"),
        ("runtime.__file__ = str(H / (TP + 'runtime-reader-v4.py'))","runtime.__file__ = str(H / (TP + 'runtime-reader-v5.py'))"),
        ("    meta = runtime.Metadata(); review = meta.read(ROOT_REVIEW)","    meta = runtime.Metadata(); review = meta.read(ROOT_REVIEW)\n    _root_review_contract(review,meta)"),
        ("    require(root_source['source_review_passed'] and root_source['all_qualification_held'], 'Actual root source review')","    require(root_source['source_review_passed'] and root_source['all_qualification_held'], 'Actual root source review')\n    _source_admission_gate(meta,review,plan,manifest,root_source)"),
        ("    meta.pinned(helper)","    require(helper==review['root_admission_helper'],'Exact MC helper before current/archive phase')\n    meta.pinned(helper)"),
        ('    def read(self, path, expected=None):\n        result = original_read','    def read(self, path, expected=None):\n        if str(Path(path).resolve()) not in self.values:\n            size=Path(path).stat().st_size\n            require(self.bytes+size+_provider_bytes<=COST["metadata_source_bytes"],"Metadata/provider budget before read")\n            require(self.bytes+size+_provider_bytes+getattr(self,"source_bytes",0)<=COST["source_meta_bytes"],"Source/metadata/provider budget before read")\n        result = original_read')]
    for line in source.splitlines():
        if 'worker-v4.py' in line or 'controller-v4.py' in line:seams.append((line,line.replace('worker-v4.py','worker-v1.py').replace('controller-v4.py','controller-v1.py')))
    for name,suffix in (('ROOT_REVIEW','reader-root-review-v1.json'),('SOURCE','reader-source-closure-v1.json'),('OUTPUT','reader-runtime-closure-v1.json'),('FINITE_GATE','reader-finite-gate-v1.json'),('FINITE','reader-finite-closure-v1.json')):
        line=next(line for line in source.splitlines() if line.startswith(name+' = H / (PREFIX +'))
        seams.append((line,name+" = H / (PREFIX + '"+suffix+"')"))
    seams.extend((('root-admit-v4.py','admission-helper-preparation-v1.py'),('prepare-{mode}-v4.json','prepare-{mode}-v1.json')))
    return change(source,seams)
def load():
    raw=BASE.read_bytes();require(hashlib.sha256(raw).hexdigest()==BASE_SHA,'Exact retained ReadyV4 original-six reader')
    provider=ModuleType('private_exact_ReadyV4_matching_reader');provider.__file__=str(BASE)
    exec(compile(raw,str(BASE),'exec'),vars(provider));provider.PREFIX,provider.WORKER_SHA,provider.CONTROLLER_SHA=PREFIX,WORKER_SHA,CONTROLLER_SHA
    saved=[]
    def compose(source,filename,*args,**kwargs):
        if filename.endswith(':frozen_original6_reader_inverse'):source=matching_source(source);saved.append(source)
        return builtins.compile(source,filename,*args,**kwargs)
    provider.compile=compose;provider.__file__=str(Path(__file__).resolve());provider._scope_prepared_workload=prepared_workload
    reader=provider.load();require(len(saved)==1,'One exact fresh reader construction')
    reader._composed_source=saved[0];reader._provider_bytes+=len(raw)
    reader._root_review_contract=root_review_contract;reader._source_admission_gate=source_admission_gate
    return reader,provider
def failure_source(provider):
    node=next(n for n in ast.parse(provider._scope_source).body if isinstance(n,ast.FunctionDef) and n.name=='main')
    return change(ast.get_source_segment(provider._scope_source,node),[
        ('actual-finite-gate-v4.json','reader-finite-gate-v1.json'),('ready_fixed_original6_reader_failure_v4','matching_control_original6_reader_failure_v1')])
def main():
    if '--run' not in sys.argv:print('{"default_off":true,"payload_bytes":0,"GPU_calls":0}');return
    reader,provider=load();namespace={**vars(provider),'load':lambda:reader,'FAILURE':H/(PREFIX+'reader-failure-v1.json')}
    exec(compile(failure_source(provider),__file__+':whole_retained_failure_wrapper_inverse','exec'),namespace);namespace['main']()
if __name__=='__main__':main()
