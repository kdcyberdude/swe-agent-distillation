"""Held original-six placement readout; exact policy earns assignment changes only."""
import ast,builtins,hashlib,json,sys
from pathlib import Path
from types import ModuleType
H=Path(__file__).resolve().parent
PREFIX='sft31-current-hardware-aware-placement-current-resume-20261011-'
READY='sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-ready-fix-'
TP='sft31-current-ten-minute-sustained-resume-20261010-'
BASE=H/(READY+'actual-reader-v4.py')
BASE_SHA='d986d2c456642c0efd74b9a38c626009a1417ad2ecae80ebe721275afd3e3447'
WORKER_SHA='0be472b991a1a0108e7f9acb7deac09fa11768815db274e58a20ce7d16a82eb6'
CONTROLLER_SHA='879c45fa9d2e685ebfdc1428b021549f1e5ecdc6fc9110ec9481e6fdb094ba6c'
PREP=dict(path=str(H/(PREFIX+'prepare-integration-v1.json')),bytes=205620,
    sha256='a7d6f5b85760922fa442fe6982cfc0bec17f66f7ce58ac05d68357cd9904bd6a')
PRIOR_PREP=dict(path=str(H/(READY+'prepare-integration-v4.json')),bytes=196782,
    sha256='45448ec94c84e1c4bd9358da57d144bca1076ebcf15602910c6e7013967df320')
LEASE=dict(path=str(H/'sft31-current-raw-resident-original6-training-readout-resume-20261009-reader-v1.py'),
    bytes=25120,sha256='3abb16c149a6959de6c1d02ffb2cc0bbbb4442a527798b4a6ed0a07756cba181')
STATE=dict(path=str(H/'sft31-current-GPU-accum-original6-resume-20261010-runtime-reader-v1.py'),
    bytes=24635,sha256='9c4edcecd3103ff670f43fad603aac11991601f8dadddca2f1d92be3ff162a59')
REQUIRED_KEYS={'GPU_AP','GPU_MF','GPU_source_admission','source_review_passed','root_authorized_after_C0',
    'leases_released','cost','job_label','reader','lease_provider','state_descriptor_provider','root_admission_helper'}
COHORT='large_SFT_fixed_hardware_aware_rank_placement_v1'
ROOT_HELPER=dict(path=str(H/(PREFIX+'root-admit-v2.py')),bytes=5340,
    sha256='faa93d9bd051c6f564a54dfa56c59d63b5819a7e860ba15c7392187a915f5a06')
GPU_AP=dict(path=str(H/(PREFIX+'admitted-integration-v1.json')),bytes=341893,
    sha256='05a1fc61bfc2f62c6976979626a338123f710c3a75271dba27180380bf0d9c39')
GPU_MF=dict(path=str(H/(PREFIX+'queue-manifest-integration-v1.json')),bytes=133289,
    sha256='d1171d00c81075d1c6d09d7d9c32851957ad21962b8dbd312ec49641e40d109b')
ROOT_SOURCE=dict(path=str(H/(PREFIX+'root-source-review-v1.json')),bytes=136085,
    sha256='69ab70681909bb7b3b222d609747466f6b9d292ce454238dcfa03b3803cb4014')
GPU_SOURCE_ADMISSION=dict(path=str(H/(PREFIX+'root-actual-admission-v1.json')),bytes=1790,
    sha256='99189dfbe641b67d90b0130ab98120a968034d484fc0f8294a9c251755762d55')

def require(ok,message):
    if not ok:raise ValueError(message)
def change(source,seams):
    changed=source
    for before,after in seams:
        require(changed.count(before)==1,'One exact placement reader seam: '+before[:80]);changed=changed.replace(before,after,1)
    inverse=changed
    for before,after in reversed(seams):
        require(inverse.count(after)==1,'One exact placement reader inverse');inverse=inverse.replace(after,before,1)
    require(inverse==source,'Whole prior reader/runtime source inverse');ast.parse(changed)
    return changed
def placement_provider():
    path=H/(PREFIX+'candidate-v1.py');raw=path.read_bytes()
    require(hashlib.sha256(raw).hexdigest()=='88ba5126a5003ad74a97c59b69fcae72aa7fab8f8f555dcdc15d6f757422e49a','Exact current placement witness provider')
    module=ModuleType('private_exact_placement_reader_policy');module.__file__=str(path)
    exec(compile(raw,str(path),'exec'),vars(module));policy=module.prior.load_policy()
    return module,policy,len(raw)+module.ROUTE.stat().st_size+module.prior.POLICY_BYTES
def prepared_workload(meta):
    prior=meta.read(Path(PRIOR_PREP['path']),{'sha256':PRIOR_PREP['sha256']})
    current=meta.pinned(PREP)
    allowed={'schema','prepared_utc','job_label','source_check','source_preparation_verification','source_sha256',
        'root_binding','held_commands','future_queue_schema','declared_earned_field_changes','hold_reason'}
    require(set(current)==set(prior)|{'hardware_aware_placement','placement_prerequisites'}
        and all(current[key]==value for key,value in prior.items() if key not in allowed),
        'Only exact two earned placement fields; every original objective/math/initializer/Adam/UUID/cap remains exact')
    require(set(current['declared_earned_field_changes'])==set(prior['declared_earned_field_changes'])|{'hardware_aware_placement','placement_prerequisites'},'Exact placement earned field declaration')
    contract=current['hardware_aware_placement']
    require(contract['root_admitted'] is False and contract['source_review_passed'] is False
        and contract['numerical_cohort']==COHORT and all(contract[key] is True for key in
        ('whole_examples_only','global_batch_membership_unchanged','global_supervised_normalization_unchanged','original_rank_state_seed_checkpoint_Adam_preserved')),
        'Frozen default-off intact placement contract')
    return current
def root_review_contract(review,meta):
    require(type(review) is dict and REQUIRED_KEYS<=set(review),'Complete root placement review before provider/source/runtime/finite phases')
    require(review['GPU_AP']==GPU_AP and review['GPU_MF']==GPU_MF and review['GPU_source_admission']==GPU_SOURCE_ADMISSION,
        'Exact actually admitted placement AP/MF/source receipt before providers')
    for key,pin in (('lease_provider',LEASE),('state_descriptor_provider',STATE)):
        require(review[key]==pin,'Exact inherited provider '+key)
    helper=review['root_admission_helper']
    require(helper==ROOT_HELPER,'Exact reviewed placement root helper V2 required')
    meta.pinned(LEASE);meta.pinned(STATE);meta.pinned(helper)
def placement_result(result,plan,prior_result,module,policy):
    orders=[b['order_by_rank'] for b in policy['batches']]
    require(result['assignment']=='hardware_aware_fixed_policy' and result['example_order']==orders[0]
        and result['placement_policy_sha256']==module.prior.POLICY_SHA256 and result['placement_orders_by_batch']==orders
        and result['numerical_cohort']==COHORT and plan['hardware_aware_placement']['orders']==orders
        and plan['hardware_aware_placement']['numerical_cohort']==COHORT
        and plan['hardware_aware_placement']['policy']==plan['placement_prerequisites']['policy'],
        'Only exact fixed hardware assignment/permutation policy and explicit new reduction cohort')
    require(prior_result['assignment']=='original' and prior_result['example_order']==list(range(6)),
        'Retained original rank assignment prerequisite remains exact')
    require(plan['GPU_UUIDs']==[g['UUID'] for g in policy['GPUs']] and len(plan['original_corpus']['batches'])==6,
        'Same six ordered physical UUIDs/global batches')
    for batch,pinned in zip(plan['original_corpus']['batches'],policy['batches']):
        require(batch['index']==pinned['batch_index'] and batch['sha256']==pinned['unchanged_global_batch_sha256']
            and batch['global_input_tokens']==pinned['global_input_tokens'] and batch['global_target_tokens']==pinned['global_target_tokens']
            and sorted(pinned['order_by_rank'])==list(range(6)),'Original batch membership/order/global supervised denominator and bijections')
def placement_row(row,plan,rank,module,policy):
    index=row['batch_index'];expected=module.witness(policy,index,rank)
    require(row['placement_witness']==expected,'Actual row exact rank/example/IDs/supervised-suffix/cohort witness')
    batch=plan['original_corpus']['batches'][index]
    require(row['batch_sha256']==expected['unchanged_global_batch_sha256']==batch['sha256']
        and row['global_input_tokens']==batch['global_input_tokens'] and row['global_target_tokens']==batch['global_target_tokens'],
        'Unchanged whole global batch and total supervised normalization on every warm/productive row')
def source_admission_gate(meta,review,plan,manifest,root_source):
    current=prepared_workload(meta)
    admission=meta.pinned(GPU_SOURCE_ADMISSION)
    require(admission['passed'] and admission['AP']==GPU_AP and admission['MF']==GPU_MF
        and admission['review']==ROOT_SOURCE and admission['source_files']==len(plan['source_sha256'])==616,
        'Exact actual root CPU admission and source-review identity/count')
    require(root_source['admission_helper']==review['root_admission_helper'],'Actual source review exact reviewed root helper')
    require(plan['placement_prerequisites']==current['placement_prerequisites']==root_source['placement_prerequisites']==plan['root_source_admission']['placement_prerequisites'],
        'Exact root review/AP placement prerequisites')
    require(plan['hardware_aware_placement']=={**current['hardware_aware_placement'],'root_admitted':True,'source_review_passed':True},'Only reviewed root placement opt-in flags earned')
    for path,digest in current['source_sha256'].items():
        require(manifest['source_sha256'][path]==plan['source_sha256'][path]==root_source['reviewed_source_sha256'][path]==digest,
            'Every published mandatory imported/provider source covered by actual root review and AP/MF')

def runtime_source(source):
    before="    require(all(result[k]==prior_result[k] for k in ('lora_rank','lora_alpha','precision','attention','activation_storage','checkpoint_cache','native_prepared_cache','native_host_input_cache','softmax','assignment','example_order')),\n            'Same current arithmetic/LoRA/layout/assignment and precision objective')"
    after="    require(all(result[k]==prior_result[k] for k in ('lora_rank','lora_alpha','precision','attention','activation_storage','checkpoint_cache','native_prepared_cache','native_host_input_cache','softmax')),\n            'Same current arithmetic/LoRA/layout and precision objective')\n    _placement_result(result,plan,prior_result)"
    seams=((before,after),('def trajectory(actual,plan,N):','def trajectory(actual,plan,N,rank):'),
        ("        require(row['nonzero_lora_a_gradient_count']", "        _placement_row(row,plan,rank)\n        require(row['nonzero_lora_a_gradient_count']"),
        ('rows=trajectory(actual,plan,N);','rows=trajectory(actual,plan,N,rank);'),
        ("'hold_reason','layer_sharded_binding','inner_mlp_replay','centered_attention','fused_attention','two_buffer_prefetch')",
         "'hold_reason','layer_sharded_binding','inner_mlp_replay','centered_attention','fused_attention','two_buffer_prefetch','hardware_aware_placement')"))
    return change(source,seams)
def placement_source(source):
    seams=[('sft31_current_P2P_fused_pack_integration_ready_fix_resume_20261010_v4','sft31_current_hardware_aware_placement_original6_resume_20261011_v1'),
        ("TP + 'runtime-reader-v4.py': '362fb5fdba6074ad6e91e2a3f795f28198311b21a2c57a2a3fab5dc25310dbe9'","TP + 'runtime-reader-v5.py': 'cad06fa5a794eece013851ed2bbaa080b34f7b4267c359cdee45ce8089883a58'"),
        ("original = pinned_source(TP + 'runtime-reader-v4.py')","original = pinned_source(TP + 'runtime-reader-v5.py')"),
        ("runtime.__file__ = str(H / (TP + 'runtime-reader-v4.py'))","runtime.__file__ = str(H / (TP + 'runtime-reader-v5.py'))"),
        ("    meta = runtime.Metadata(); review = meta.read(ROOT_REVIEW)","    meta = runtime.Metadata(); review = meta.read(ROOT_REVIEW)\n    _root_review_contract(review,meta)"),
        ("    require(root_source['source_review_passed'] and root_source['all_qualification_held'], 'Actual root source review')","    require(root_source['source_review_passed'] and root_source['all_qualification_held'], 'Actual root source review')\n    _source_admission_gate(meta,review,plan,manifest,root_source)"),
        ("    meta.pinned(helper)","    require(helper==review['root_admission_helper'],'Exact current helper reviewed before actual source phase')\n    meta.pinned(helper)"),
        ('    def read(self, path, expected=None):\n        result = original_read',
         '    def read(self, path, expected=None):\n        if str(Path(path).resolve()) not in self.values:\n            size=Path(path).stat().st_size\n            require(self.bytes+size+_provider_bytes<=COST["metadata_source_bytes"],"Metadata/provider budget before read")\n            require(self.bytes+size+_provider_bytes+getattr(self,"source_bytes",0)<=COST["source_meta_bytes"],"Source/metadata/provider budget before read")\n        result = original_read'),
        ("        'sft31-current-P2P-two-buffer-prefetch-resume-20261010-candidate-v1.py'):","        'sft31-current-P2P-two-buffer-prefetch-resume-20261010-candidate-v1.py',\n        PREFIX+'candidate-v1.py',\n        'sft31-current-hardware-aware-placement-resume-20261010-training-route-v1.py',\n        'sft31-current-hardware-aware-placement-resume-20261010-policy-v1.json'):"),
        ("    archive.update(schema='root_actual_training_source_archive_closure_v1',","    archive.update(schema='root_actual_training_source_archive_closure_v1', numerical_cohort=_placement_cohort,"),
        ("        qualification=result['qualification'])","        qualification=result['qualification'],numerical_cohort=_placement_cohort)"),
        ("        qualification=result['qualification'], scope='Actual finite function returned successfully; large report export remains pending')","        qualification=result['qualification'], numerical_cohort=_placement_cohort, scope='Actual finite function returned successfully; large report export remains pending')"),
        ('        finite_payload_values_held=True, created_utc=',"        finite_payload_values_held=True, numerical_cohort=_placement_cohort, placement_all42_rank_rows_verified=True, numerical_qualified=False, performance_qualified=False, training_quality_qualified=False, comparable_gain_held=True, created_utc=")]
    for line in source.splitlines():
        if 'worker-v4.py' in line or 'controller-v4.py' in line:
            seams.append((line,line.replace('worker-v4.py','worker-v1.py').replace('controller-v4.py','controller-v1.py')))
    for name,suffix in (('ROOT_REVIEW','reader-root-review-v1.json'),('SOURCE','reader-source-closure-v1.json'),
        ('OUTPUT','reader-runtime-closure-v1.json'),('FINITE_GATE','reader-finite-gate-v1.json'),('FINITE','reader-finite-closure-v1.json')):
        line=next(line for line in source.splitlines() if line.startswith(name+' = H / (PREFIX +'))
        seams.append((line,name+" = H / (PREFIX + '"+suffix+"')"))
    seams.extend((('root-admit-v4.py','root-admit-v2.py'),('prepare-{mode}-v4.json','prepare-{mode}-v1.json')))
    return change(source,seams)
def load():
    raw=BASE.read_bytes();require(hashlib.sha256(raw).hexdigest()==BASE_SHA,'Exact retained ReadyV4 original-six source/finite reader')
    provider=ModuleType('private_exact_ReadyV4_placement_reader');provider.__file__=str(BASE)
    exec(compile(raw,str(BASE),'exec'),vars(provider))
    provider.PREFIX,provider.WORKER_SHA,provider.CONTROLLER_SHA=PREFIX,WORKER_SHA,CONTROLLER_SHA
    saved=[]
    def compose(source,filename,*args,**kwargs):
        if filename.endswith(':frozen_original6_reader_inverse'):source=placement_source(source);saved.append(source)
        return builtins.compile(source,filename,*args,**kwargs)
    provider.compile=compose;provider.__file__=str(Path(__file__).resolve())
    provider._scope_prepared_workload=prepared_workload
    reader=provider.load();require(len(saved)==1,'One exact placement reader construction')
    reader._composed_source=saved[0];module,policy,extra=placement_provider();reader._provider_bytes+=len(raw)+extra
    reader._root_review_contract=root_review_contract;reader._source_admission_gate=source_admission_gate;reader._placement_cohort=COHORT
    def compile_runtime(source,filename,*args,**kwargs):
        if filename.endswith(':whole_TP_runtime_inverse'):
            source=runtime_source(source);reader._placement_runtime_source=source
        return builtins.compile(source,filename,*args,**kwargs)
    original_bind=reader.bind
    def bind():
        # bind constructs its private module globals; supply exact callbacks at its exec seam.
        callbacks=dict(_placement_result=lambda result,plan,prior:placement_result(result,plan,prior,module,policy),
            _placement_row=lambda row,plan,rank:placement_row(row,plan,rank,module,policy))
        def execution(code,namespace,locals=None):
            if code.co_filename.endswith(':whole_TP_runtime_inverse'):namespace.update(callbacks)
            builtins.exec(code,namespace,locals)
        reader.exec=execution
        return original_bind()
    reader.compile=compile_runtime;reader.bind=bind
    return reader,provider
def failure_source(provider):
    node=next(n for n in ast.parse(provider._scope_source).body if isinstance(n,ast.FunctionDef) and n.name=='main')
    return change(ast.get_source_segment(provider._scope_source,node),[
        ('actual-finite-gate-v4.json','reader-finite-gate-v1.json'),
        ('ready_fixed_original6_reader_failure_v4','placement_original6_reader_failure_v1')])
def main():
    if '--run' not in sys.argv:print('{"default_off":true,"payload_bytes":0,"GPU_calls":0}');return
    reader,provider=load()
    namespace={**vars(provider),'load':lambda:reader,'FAILURE':H/(PREFIX+'reader-failure-v1.json')}
    exec(compile(failure_source(provider),__file__+':whole_retained_failure_wrapper_inverse','exec'),namespace)
    namespace['main']()
if __name__=='__main__':main()
