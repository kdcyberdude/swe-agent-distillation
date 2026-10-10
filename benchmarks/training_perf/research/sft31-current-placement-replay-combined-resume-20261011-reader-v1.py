"""Default-off Arm A original-six source/runtime and one-pass finite readout."""
import ast,builtins,hashlib,json,sys
from pathlib import Path
from types import ModuleType
H=Path(__file__).resolve().parent
PREFIX='sft31-current-placement-replay-combined-resume-20261011-'
CACHE='sft31-current-gate-up-base-cache-resume-20261010-'
PLACEMENT='sft31-current-hardware-aware-placement-current-resume-20261011-'
READY='sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-ready-fix-'
PREP=dict(path=str(H/(PREFIX+'prepare-integration-v1.json')),bytes=217867,sha256='5aeec6a54b2085cccdac5d6d8a89776134271274ea86342cd661d6d425f10900')
PRIOR_PREP=dict(path=str(H/(READY+'prepare-integration-v4.json')),bytes=196782,sha256='45448ec94c84e1c4bd9358da57d144bca1076ebcf15602910c6e7013967df320')
ROOT_HELPER=dict(path=str(H/(PREFIX+'admission-helper-preparation-v1.py')),bytes=4214,sha256='5ec067ab8225870129e010bbb795990f10bae24f1d506c5d1b32e6d2ea3c93ae')
SOURCE_PINS={CACHE+'actual-reader-v2.py':'a5e257dbe3de3ff900737ae04e56bdf627cd5e6e2b5e48bae147a2e9b919f0ff',
    PLACEMENT+'reader-v1.py':'3c32b22315b37631d81663950cfc31433a2523d0996b39f3e21b646410402aa1'}
WORKER_SHA='60549f9ed712e888d4d6865cb33f67160d3008c48d4b2e91b9693ea948bc2cd5'
CONTROLLER_SHA='348a89b3376bafe9779e0ebaa108ccb0d0fa40e98708266a57350629918503fa'
TRAINING_SHA='d18417a5fa13bce5bb33f3552c71cd3270ee705f85c737b9a5cecd3fbbda7347'
REQUIRED_KEYS={'GPU_AP','GPU_MF','GPU_source_admission','source_review_passed','root_authorized_after_C0',
    'leases_released','cost','job_label','reader','lease_provider','state_descriptor_provider','root_admission_helper',
    'placement_prerequisites','gate_up_cache_prerequisites'}
COHORT='large_SFT_fixed_hardware_aware_rank_placement_v1'
JOB_LABEL='sft31_current_placement_replay_combined_original6_resume_20261011_v1'
def require(ok,message):
    if not ok:raise ValueError(message)
def module(name):
    path=H/name;raw=path.read_bytes();require(hashlib.sha256(raw).hexdigest()==SOURCE_PINS[name],'Exact frozen reader provider '+name)
    value=ModuleType('private_Arm_A_'+name);value.__file__=str(path);exec(compile(raw,str(path),'exec'),vars(value));return value,len(raw)
def change(source,seams):
    original=source
    for before,after in seams:require(source.count(before)==1,'One exact joint reader seam: '+before[:80]);source=source.replace(before,after,1)
    inverse=source
    for before,after in reversed(seams):require(inverse.count(after)==1,'One exact joint inverse');inverse=inverse.replace(after,before,1)
    require(inverse==original,'Whole retained source inverse')
    ast.parse(source);return source
def prepared_workload(meta,reader):
    prior=meta.read(Path(PRIOR_PREP['path']),{'sha256':PRIOR_PREP['sha256']});current=meta.pinned(PREP)
    added={'hardware_aware_placement','placement_prerequisites','gate_up_base_cache','gate_up_cache_prerequisites','expected_cache_counts'}
    allowed={'schema','prepared_utc','job_label','source_check','source_preparation_verification','source_sha256',
        'root_binding','held_commands','future_queue_schema','declared_earned_field_changes','hold_reason'}
    require(set(current)==set(prior)|added and all(current[k]==v for k,v in prior.items() if k not in allowed),
        'Only five earned Arm A fields; original objective/math/corpus/checkpoint/Adam/UUID/caps exact')
    require(set(current['declared_earned_field_changes'])==set(prior['declared_earned_field_changes'])|added
        and current['source_check']['executed_training_source_sha256']==TRAINING_SHA,'Exact earned field declaration and executed body')
    place=current['hardware_aware_placement']
    require(place['root_admitted'] is False and place['source_review_passed'] is False and place['numerical_cohort']==COHORT
        and all(place[k] is True for k in ('whole_examples_only','global_batch_membership_unchanged','global_supervised_normalization_unchanged','original_rank_state_seed_checkpoint_Adam_preserved')),
        'Frozen intact whole-example placement and new reduction cohort')
    require(current['gate_up_base_cache']==dict(root_admitted=False,source_review_passed=False,layers=list(range(60)),roles=['gate_proj','up_proj'],
        cap_bytes_per_rank=11333468160,represented_input_equality=True,original_native_input_VJP=True,grouped_cached_pair_witness=True)
        and current['expected_cache_counts']==reader.cache_counts(6) and current['gate_up_cache_prerequisites']==reader.cache_prerequisites,
        'Exact cache arithmetic/equality/native VJP and frozen five prerequisites')
    require(current['placement_prerequisites']==reader.placement_prerequisites,'Exact thirteen reviewed source/historical closure identities')
    return current
def root_review_contract(review,meta):
    require(type(review) is dict and REQUIRED_KEYS<=set(review),'Complete14 root keys before provider/source/runtime/finite phases')
    for key,suffix in (('GPU_AP','admitted-integration-v1.json'),('GPU_MF','queue-manifest-integration-v1.json'),('GPU_source_admission','root-actual-admission-v1.json')):
        ref=review[key];require(type(ref) is dict and set(ref)=={'path','bytes','sha256'} and ref['path']==str(H/(PREFIX+suffix))
            and type(ref['bytes']) is int and 0<ref['bytes']<=4<<20 and type(ref['sha256']) is str and len(ref['sha256'])==64,'Exact future immutable root reference '+key)
    require(review['job_label']==JOB_LABEL and review['root_admission_helper']==ROOT_HELPER,'Exact Arm A label/helper')
    for key,pin in (('lease_provider',LEASE),('state_descriptor_provider',STATE)):require(review[key]==pin,'Exact inherited provider '+key)
    current=meta.pinned(PREP)
    for key in ('placement_prerequisites','gate_up_cache_prerequisites'):require(review[key]==current[key],'Exact root prerequisite map '+key)
    meta.pinned(LEASE);meta.pinned(STATE);meta.pinned(ROOT_HELPER)
def source_admission_gate(meta,review,plan,manifest,root_source,reader):
    current=prepared_workload(meta,reader);admission=meta.pinned(review['GPU_source_admission'])
    require(admission['passed'] and admission['AP']==review['GPU_AP'] and admission['MF']==review['GPU_MF']
        and admission['review']['path']==str(H/(PREFIX+'root-source-review-v1.json')) and admission['mode']=='integration'
        and admission['actual_productive_updates_required']==6 and admission['source_files']==len(plan['source_sha256'])==659,'Actual root original-six source admission')
    require(root_source['admission_helper']==ROOT_HELPER,'Current actually reviewed root helper')
    for key in ('current_MLP_prerequisites','combined_actual_prerequisites','placement_prerequisites','gate_up_cache_prerequisites'):
        require(plan[key]==current[key]==root_source[key]==plan['root_source_admission'][key],'All four exact root/AP prerequisite maps: '+key)
    for key in ('hardware_aware_placement','gate_up_base_cache'):
        require(plan[key]=={**current[key],'root_admitted':True,'source_review_passed':True},'Only reviewed explicit opt-in '+key)
    require(plan['expected_cache_counts']==current['expected_cache_counts'] and plan['source_check']==current['source_check'],'Exact counts/source and represented global workload')
    expected={**current['source_sha256'],PREP['path']:PREP['sha256'],admission['review']['path']:admission['review']['sha256']}
    require(plan['source_sha256']==expected and manifest['source_sha256']=={**expected,review['GPU_AP']['path']:review['GPU_AP']['sha256']},'Exact657 PREP/659 AP/660 MF registry')
    for path,digest in current['source_sha256'].items():require(root_source['reviewed_source_sha256'][path]==digest,'Every mandatory placement/cache/current provider published')
def combined_source(source,cache):
    original=cache.cache_source(source)
    seams=[('sft31_current_gate_up_base_cache_integration_resume_20261010_v4',JOB_LABEL),
        ('root-admit-v4-complete-provider-map-v1.py','admission-helper-preparation-v1.py'),
        ('prepare-{mode}-v4.json','prepare-{mode}-v1.json'),
        ("PREFIX + 'binding-v2.py'","'"+CACHE+"binding-v2.py'"),
        ("    meta = runtime.Metadata(); review = meta.read(ROOT_REVIEW)","    meta = runtime.Metadata(); review = meta.read(ROOT_REVIEW, _entry_review_pin)"),
        ("    helper = root_source['admission_helper']","    _source_admission_gate(meta, review, plan, manifest, root_source)\n    helper = root_source['admission_helper']"),
        ("    globals()['cache_prerequisites'] = count_provider._cache_refs","    globals()['cache_prerequisites'] = count_provider._cache_refs\n    globals()['placement_prerequisites'] = count_provider.placement_prerequisites()"),
        ("parser.add_argument('--root-review', type=Path); parser.add_argument('--leases-released', action='store_true'); args = parser.parse_args()",
         "parser.add_argument('--root-runtime-review', dest='root_review', type=Path); args = parser.parse_args()"),
        ('require(args.root_review == ROOT_REVIEW and args.leases_released','require(args.root_review == ROOT_REVIEW'),
        ('    started = time.monotonic()\n    runtime, helpers, source_close, controller, worker = bind()',
         '    started = time.monotonic()\n    _entry_contract(ROOT_REVIEW)\n    runtime, helpers, source_close, controller, worker = bind()')]
    for line in original.splitlines():
        if 'worker-v4.py' in line or 'controller-v4.py' in line:seams.append((line,line.replace('worker-v4.py','worker-v1.py').replace('controller-v4.py','controller-v1.py')))
    for name,suffix in (('ROOT_REVIEW','reader-root-review-v1.json'),('SOURCE','reader-source-closure-v1.json'),('OUTPUT','reader-runtime-closure-v1.json'),('FINITE_GATE','reader-finite-gate-v1.json'),('FINITE','reader-finite-closure-v1.json')):
        line=next(l for l in original.splitlines() if l.startswith(name+' = H /'));seams.append((line,name+' = H / '+repr(PREFIX+suffix)))
    return cache.change(original,seams)
def load():
    global LEASE,STATE
    cached,cache_bytes=module(CACHE+'actual-reader-v2.py');placement,place_bytes=module(PLACEMENT+'reader-v1.py')
    cache=cached._v2_namespace
    LEASE,STATE=cache.LEASE,cache.STATE
    cache.PREFIX,cache.WORKER_SHA,cache.CONTROLLER_SHA,cache.ROOT_HELPER=PREFIX,WORKER_SHA,CONTROLLER_SHA,ROOT_HELPER
    cache.prepared_workload=prepared_workload;cache.root_review_contract=root_review_contract
    cache_source=cache.cache_source
    cache.cache_source=lambda s:combined_source(s,type('ExactCacheSource',(),{'cache_source':staticmethod(cache_source),'change':staticmethod(cache.change)}))
    cache.__file__=str(Path(__file__).resolve())
    reader,provider=cached.load();reader._provider_bytes+=cache_bytes+place_bytes+Path(__file__).stat().st_size
    policy_module,policy,extra=placement.placement_provider();reader._provider_bytes+=extra
    composition=ast.get_source_segment(provider._scope_source,next(n for n in ast.parse(provider._scope_source).body if isinstance(n,ast.FunctionDef) and n.name=='compose_provider'))
    composition=change(composition,[
        ("        require(current.suffix not in ('.json', '.safetensors', '.pt', '.pth', '.npy', '.npz'),\n            'Module composition reads source only')",
         "        if current == _policy_path:\n            require(current.stat().st_size == 27495, 'Exact source-policy metadata size')\n            reader._provider_bytes += 27495\n            require(reader._provider_bytes <= reader.COST['metadata_source_bytes'], 'Policy/provider metadata budget')\n        else:\n            require(current.suffix not in ('.json', '.safetensors', '.pt', '.pth', '.npy', '.npz'), 'Module composition reads source only')")])
    provider.__dict__['_policy_path']=policy_module.prior.POLICY.resolve()
    exec(compile(composition,__file__+':exact_composition_pinned_policy_metadata_only_inverse','exec'),vars(provider))
    reader._composition_source=composition
    reader._root_review_contract=root_review_contract;reader._source_admission_gate=lambda *args:source_admission_gate(*args,reader)
    def entry(path):
        raw=path.read_bytes();require(len(raw)<=4<<20,'Root permit cap before JSON parse')
        # stat is checked before read; this callback executes before bind or any actual phase.
        review=json.loads(raw);require(type(review) is dict and REQUIRED_KEYS<=set(review),'Complete14 root keys before any provider binding')
        require(review['source_review_passed'] is True and review['root_authorized_after_C0'] is True and review['leases_released'] is True
            and review['cost']==reader.COST and review['job_label']==JOB_LABEL,'Exact successful C0/released lease/cost authorization')
        reader._entry_review_pin=dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest());reader._provider_bytes+=len(raw)
    def bounded_entry(path):require(path.stat().st_size<=4<<20,'Root permit stat cap before read');entry(path)
    reader._entry_contract=bounded_entry
    placement_raw=(H/(PLACEMENT+'reader-v1.py')).read_text()
    node=next(n for n in ast.parse(placement_raw).body if isinstance(n,ast.FunctionDef) and n.name=='runtime_source')
    placement_body=change(ast.get_source_segment(placement_raw,node),[
        ("'fused_attention','two_buffer_prefetch')", "'fused_attention','two_buffer_prefetch','gate_up_base_cache')"),
        ("'fused_attention','two_buffer_prefetch','hardware_aware_placement')", "'fused_attention','two_buffer_prefetch','gate_up_base_cache','hardware_aware_placement')")])
    placement_namespace={**vars(placement)}
    exec(compile(placement_body,__file__+':exact_placement_runtime_callback_joint_cache_allowance_inverse','exec'),placement_namespace)
    reader._placement_callback_source=placement_body
    original_change=cache.change
    def runtime_change(source,seams):
        result=original_change(source,seams)
        if any(before=='a7e6f4181d9c93cbf53c764df3b2edbde0b5627cf305d56db9fc304d3d3a79d9' for before,_ in seams):
            result=placement_namespace['runtime_source'](result);reader._placement_runtime_source=result
        return result
    cache.change=runtime_change
    old_bind=reader.bind
    def bind():
        callbacks=dict(_placement_result=lambda a,p,b:placement.placement_result(a,p,b,policy_module,policy),
            _placement_row=lambda row,plan,rank:placement.placement_row(row,plan,rank,policy_module,policy))
        def execution(code,namespace,locals=None):
            if code.co_filename.endswith(':whole_TP_runtime_inverse'):namespace.update(callbacks)
            builtins.exec(code,namespace,locals)
        reader.exec=execution;return old_bind()
    reader.bind=bind
    old_close=reader.close
    def close(runtime,helpers,source_close,controller,worker,meta,review):
        previous={k:getattr(worker,k,None) for k in ('read','write')};existed={k:hasattr(worker,k) for k in previous}
        try:
            result=old_close(runtime,helpers,source_close,controller,worker,meta,review)
            result.update(schema='placement_replay_Arm_A_original6_runtime_source_closure_v1',numerical_cohort=COHORT,
                placement_all42_rank_rows_verified=True,fit_qualified=False,numerical_qualified=False,performance_qualified=False,
                training_quality_qualified=False,comparable_gain_held=True)
            return result
        finally:
            for key,value in previous.items():
                if existed[key]:setattr(worker,key,value)
                elif hasattr(worker,key):delattr(worker,key)
    reader.close=close;reader._placement=placement;reader._policy_module=policy_module;reader._policy=policy
    return reader,provider
def failure_source(provider):
    node=next(n for n in ast.parse(provider._scope_source).body if isinstance(n,ast.FunctionDef) and n.name=='main')
    return change(ast.get_source_segment(provider._scope_source,node),[('actual-finite-gate-v4.json','reader-finite-gate-v1.json'),
        ('ready_fixed_original6_reader_failure_v4','placement_replay_Arm_A_original6_reader_failure_v1')])
def main():
    if '--run' not in sys.argv:print('{"default_off":true,"payload_bytes":0,"GPU_calls":0}');return
    reader,provider=load();namespace={**vars(provider),'load':lambda:reader,'FAILURE':H/(PREFIX+'reader-failure-v1.json')}
    exec(compile(failure_source(provider),__file__+':whole_retained_failure_wrapper_inverse','exec'),namespace);namespace['main']()
if __name__=='__main__':main()
