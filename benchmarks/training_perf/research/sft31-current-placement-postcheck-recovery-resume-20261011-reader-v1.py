"""Held readout of one exact failed outer placement postcheck and clean child."""
import ast,builtins,hashlib,json,sys
from pathlib import Path
from types import ModuleType
H=Path(__file__).resolve().parent
P='sft31-current-placement-postcheck-recovery-resume-20261011-'
OLD='sft31-current-hardware-aware-placement-current-resume-20261011-'
BASE=dict(path=str(H/(OLD+'reader-v1.py')),bytes=17333,sha256='3c32b22315b37631d81663950cfc31433a2523d0996b39f3e21b646410402aa1')
VALIDATOR=dict(path=str(H/(P+'validator-v1.py')),bytes=6003,sha256='572935dd5896a0aea1b4138ce07eb511618da2b8a72e84f18571c6eb55f05768')
RECOVERY=dict(path=str(H/(P+'proof-v1.json')),bytes=27755,sha256='fb9bfe0b2dff4f0545dd5149fbd9e658a827a76edf5f0ef3a33dff00912203ce')
INDEPENDENT=dict(path=str(H/(P+'validator-independent-review-v1.json')),bytes=23379,sha256='d8c897748e0a978a089478dc727a84e3115fc3832a3ffcdd88f2a34470948257')
QUEUE=dict(path=str(H.parent/'gpu_queue.py'),bytes=25281,sha256='f5d6904ef14ab0d935f4ebe6e3674ab5caea5e24f993284a5d4eeace9e77dc06')
RESOURCE_SCOPE='configured_sampled_queue_enforcement_no_reported_violation_peaks_coverage_fit_unknown_v1'
EXTRA_KEYS={'postcheck_recovery','postcheck_recovery_review','queue_source_provider',
    'exact_failed_outer_postcheck_recovery_authorized','sampled_resource_recovery_authorized','recovery_resource_scope'}

def require(ok,message):
    if not ok:raise ValueError(message)
def pin(path):
    raw=Path(path).read_bytes();return dict(path=str(Path(path).resolve()),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
def module(ref,name):
    require(pin(ref['path'])==ref,'Exact frozen recovery provider '+name)
    value=ModuleType(name);value.__file__=ref['path'];exec(compile(Path(ref['path']).read_bytes(),ref['path'],'exec'),vars(value));return value
def root_contract(review,meta,base):
    require(type(review) is dict and base.REQUIRED_KEYS|EXTRA_KEYS<=set(review),'Complete18 root keys before all recovery phases')
    require(review['postcheck_recovery']==RECOVERY and review['postcheck_recovery_review']==INDEPENDENT
        and review['queue_source_provider']==QUEUE and review['recovery_resource_scope']==RESOURCE_SCOPE
        and review['exact_failed_outer_postcheck_recovery_authorized'] is True and review['sampled_resource_recovery_authorized'] is True,
        'Exact independently reviewed postcheck and acknowledged narrower resource scope')
    base.root_review_contract(review,meta)
    for ref in (RECOVERY,INDEPENDENT,QUEUE):meta.pinned(ref)
def recovery_record(meta):
    record=meta.pinned(RECOVERY);independent=meta.pinned(INDEPENDENT)
    require(record['schema']=='exact_placement_failed_outer_postcheck_CPU_recovery_v1' and all(record[key] is True for key in
        ('passed','packing_postcheck_recovery_passed','source_only_math_unchanged','child_metadata_original6_counts_and_cleanup_passed',
         'outer_C0_failed_immutable','all42_selected_example_and_global_objective_witnesses_passed',
         'whole_verifier_inverse_only_rank_length_lookup','all_other_original_verifier_predicates_retained'))
        and record['outer_exit_code']==1 and record['child_exit_code']==0 and record['job_artifact_writes']==0
        and record['original_failure_reproduced']=='Exact varying-length packing volume and every fill restoration',
        'One earned exact accounting failure, clean original-six child; no generic C0 exception')
    require(independent['source_review_passed'] and not independent['blockers']
        and independent['evidence'][RECOVERY['path']]==RECOVERY
        and independent['reviewed_source_sha256'][VALIDATOR['path']]==VALIDATOR['sha256']
        and independent['outer_exit_code']==1 and independent['child_exit_code']==0
        and independent['all42_policy_witnesses_verified'] and independent['all_other_original_verifier_predicates_retained'],
        'Published independent validator map and exact recovery receipt')
    return record
def log_metadata(meta,ref,cost,provider_bytes):
    path=Path(ref['path']).resolve();key=str(path)
    if key in meta.values:
        require(meta.pins[key]==ref,'Stable cached exact postcheck log');return meta.values[key]
    before=path.stat();require(before.st_size==ref['bytes']<=32*2**10,'One bounded retained postcheck text metadata file')
    require(meta.bytes+before.st_size+provider_bytes<=cost['metadata_source_bytes']
        and meta.bytes+before.st_size+provider_bytes+getattr(meta,'source_bytes',0)<=cost['source_meta_bytes'],'Text metadata charged before read')
    raw=path.read_bytes();after=path.stat()
    require((before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns)==(after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns)
        and len(raw)==ref['bytes'] and hashlib.sha256(raw).hexdigest()==ref['sha256'],'Exact immutable retained postcheck log bytes')
    value=raw.decode();meta.bytes+=len(raw);meta.values[key]=value;meta.pins[key]=dict(ref);return value
def failure_gate(meta,review,plan,manifest,validator,reader):
    root_contract(review,meta,reader._placement_base)
    record=recovery_record(meta);require(record['job_label']==plan['job_label']==validator.LABEL,'One exact failed placement job')
    evidence=record['evidence'];outer=meta.pinned(evidence[str(validator.JOB/'receipt.json')]);child=meta.pinned(evidence[str(validator.ACTIVE/'receipt.json')])
    require(evidence[str(validator.AP)]==review['GPU_AP'] and evidence[str(validator.MF)]==review['GPU_MF'],'Exact unchanged actual AP/MF in recovery evidence')
    log=log_metadata(meta,evidence[str(validator.JOB/'log.txt')],reader.COST,reader._provider_bytes)
    validator.failure_gate(outer,child,log,plan,manifest,evidence)
    return record,outer,child
def recovered_C0(receipt,child,meta,plan,manifest,review,validator,reader):
    _,outer,actual_child=failure_gate(meta,review,plan,manifest,validator,reader)
    require(receipt==outer and (child is None or child==actual_child),'Exact same immutable failed receipt and completed child at each gate')
    return True
def parent_summary(meta,review,plan,manifest,receipt,child,result,validator,reader):
    record,outer,actual_child=failure_gate(meta,review,plan,manifest,validator,reader)
    require(receipt==outer and child==actual_child and result['measured_loop']['updates']==6,'Exact retained child endpoint for RAM parent descriptor')
    require(not (validator.JOB/'worker/result.json').exists(),'Missing failed parent summary stays missing; no fabricated job file')
    return dict(schema='exact_failed_outer_clean_child_RAM_parent_descriptor_v1',job_label=validator.LABEL,
        original_outer_exit_code=1,child_exit_code=0,productive_Adam_updates=6,postcheck_recovery=RECOVERY,
        all42_witnesses_revalidated_by_recovery=True,resource_scope=RESOURCE_SCOPE,
        controller_wall_seconds_upper_bound=outer['wall_seconds'],peak_tree_RSS_bytes=None,peak_board_increment_MiB=None,
        sensor_coverage=None,fit_qualified=False,original_parent_summary_missing=True)
def summary_gate(summary,N):
    require(summary['schema']=='exact_failed_outer_clean_child_RAM_parent_descriptor_v1' and summary['productive_Adam_updates']==N==6
        and summary['original_outer_exit_code']==1 and summary['child_exit_code']==0 and summary['postcheck_recovery']==RECOVERY
        and summary['all42_witnesses_revalidated_by_recovery'] is True and summary['original_parent_summary_missing'] is True,
        'Explicit recovered RAM parent descriptor; original route/runtime predicates still mandatory')
    return True
def resources(summary,child,receipt,plan,meta,review):
    summary_gate(summary,6);require(review['recovery_resource_scope']==summary['resource_scope']==RESOURCE_SCOPE
        and review['sampled_resource_recovery_authorized'] is True and review['queue_source_provider']==QUEUE,'Exact changed resource scope authorized')
    meta.pinned(QUEUE)
    require(summary['peak_tree_RSS_bytes'] is None and summary['peak_board_increment_MiB'] is None and summary['sensor_coverage'] is None
        and summary['fit_qualified'] is False,'Peaks, sensor coverage and fit remain unknown')
    require(child['exit_code']==0 and child['whole_child_wall_seconds']<=plan['budget']['child_seconds']
        and 0<receipt['wall_seconds']==summary['controller_wall_seconds_upper_bound']<=min(plan['budget']['controller_seconds'],plan['budget']['queue_seconds'])
        and receipt['reason']=='completed' and not receipt.get('timed_out') and not receipt.get('resource_violation'),
        'Actual child wall plus conservative whole-job upper bound and no reported sampled queue violation')
    return True
def verify_recovered(controller,worker,meta,plan,validator,policy):
    record=recovery_record(meta);captured=[];missing=object();old={k:getattr(worker,k,missing) for k in ('read','write')}
    try:
        worker.read=meta.read;worker.write=lambda path,value:captured.append((str(path),value))
        controller['verify_combined'](validator.ACTIVE,plan)
    finally:
        for k,v in old.items():
            if v is missing:delattr(worker,k)
            else:setattr(worker,k,v)
    require(len(captured)==1 and captured[0][0]==str(validator.ACTIVE/'all-rank-combined-closure.json')
        and captured[0][1]==record['corrected_closure_in_memory'] and captured[0][1]['passed'],
        'Full independently rerun selected-policy verifier exactly matches pinned RAM recovery closure')
    return captured[0][1]
def outer_source(source,base):
    old_block="    captured = []\n    worker.read, worker.write = meta.read, lambda path, value: captured.append(value)\n    controller['verify_combined'](ACTIVE, plan)\n    joined = meta.read(ACTIVE / 'all-rank-combined-closure.json')\n    require(len(captured) == 1 and joined == captured[0] and joined['passed'], 'Actual six-rank controller closure matches independently revalidated receipts')"
    seams=[("    receipt = meta.read(JOB / 'receipt.json')","    _recovery_gate(meta,review,plan,manifest)\n    receipt = meta.read(JOB / 'receipt.json')"),
        ("receipt['exit_code'] == 0 and receipt['reason'] == 'completed'","_recovered_C0(receipt,None,meta,plan,manifest,review) and receipt['reason'] == 'completed'"),
        (old_block,'    joined = _verify_recovered(controller,worker,meta,plan)'),
        ("    archive.update(schema='root_actual_training_source_archive_closure_v1',","    archive.update(original_outer_C0_failed=True, original_outer_exit_code=1, successful_child_exit_code=0, exact_postcheck_recovery=_recovery_pin, resource_scope=_recovery_resource_scope, peak_resource_observations=None, fit_qualified=False, schema='root_actual_training_source_archive_closure_v1',"),
        ("        qualification=result['qualification'],numerical_cohort=_placement_cohort)","        qualification=result['qualification'],numerical_cohort=_placement_cohort,original_outer_C0_failed=True,exact_postcheck_recovery=_recovery_pin,resource_scope=_recovery_resource_scope,fit_qualified=False)"),
        ("        qualification=result['qualification'], numerical_cohort=_placement_cohort, scope=","        qualification=result['qualification'], original_outer_C0_failed=True,exact_postcheck_recovery=_recovery_pin,resource_scope=_recovery_resource_scope,fit_qualified=False,numerical_cohort=_placement_cohort, scope="),
        ("        finite_payload_values_held=True,","        original_outer_C0_failed=True, original_outer_exit_code=1, successful_child_exit_code=0, exact_postcheck_recovery=_recovery_pin, recovered_parent_summary_memory_only=True, resource_scope=_recovery_resource_scope, peak_resource_observations=None, sensor_coverage=None, fit_qualified=False, recovered_timing_qualified=False, finite_payload_values_held=True,")]
    for name,suffix in (('ROOT_REVIEW','reader-root-review-v1.json'),('SOURCE','reader-source-closure-v1.json'),('OUTPUT','reader-runtime-closure-v1.json'),('FINITE_GATE','reader-finite-gate-v1.json'),('FINITE','reader-finite-closure-v1.json')):
        before=next(l for l in source.splitlines() if l.startswith(name+' = H /'))
        seams.append((before,name+' = H / '+repr(P+suffix)))
    return base.change(source,seams)
def runtime_source(source,base):
    tree=ast.parse(source);close=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='close')
    summary=next(n for n in close.body if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call)
        and any(isinstance(a,ast.Constant) and a.value=='Actual cohort summary' for a in n.value.args))
    resource_guard=next(n for n in close.body if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call)
        and any(isinstance(a,ast.Constant) and a.value=='Wholechild/controller/board/host caps' for a in n.value.args))
    before="outer,receipt,summary,inner,child,config,result=[meta.read(p) for p in (job/'launch.json',job/'receipt.json',job/'worker/result.json',active/'launch.json',active/'receipt.json',active/'config.json',active/'result.json')]"
    after="outer,receipt,inner,child,config,result=[meta.read(p) for p in (job/'launch.json',job/'receipt.json',active/'launch.json',active/'receipt.json',active/'config.json',active/'result.json')]\n    summary=_recovery_parent_summary(meta,review,plan,manifest,receipt,child,result)"
    return base.change(source,[(before,after),("receipt['exit_code']==0 and not receipt.get('timed_out')","_recovered_C0(receipt,child,meta,plan,manifest,review) and not receipt.get('timed_out')"),
        (ast.get_source_segment(source,summary),'require(_recovery_summary_gate(summary,N),\'Explicit exact failed-parent/clean-child recovery descriptor\')'),
        (ast.get_source_segment(source,resource_guard),"require(_recovery_resources(summary,child,receipt,plan,meta,review),'Explicit sampled enforcement scope; observed peaks, coverage and fit unknown')")])
def load():
    base=module(BASE,'private_frozen_placement_reader1');base.__file__=str(Path(__file__).resolve())
    outer_before, runtime_before=base.placement_source,base.runtime_source
    base.placement_source=lambda s:outer_source(outer_before(s),base)
    base.runtime_source=lambda s:runtime_source(runtime_before(s),base)
    reader,provider=base.load();reader._placement_base=base;validator=module(VALIDATOR,'private_exact_placement_failure_validator')
    _,policy,_=base.placement_provider();reader._provider_bytes+=BASE['bytes']+VALIDATOR['bytes']
    reader._root_review_contract=lambda review,meta:root_contract(review,meta,base)
    reader._recovery_gate=lambda meta,review,plan,manifest:failure_gate(meta,review,plan,manifest,validator,reader)
    reader._recovered_C0=lambda receipt,child,meta,plan,manifest,review:recovered_C0(receipt,child,meta,plan,manifest,review,validator,reader)
    reader._verify_recovered=lambda controller,worker,meta,plan:verify_recovered(controller,worker,meta,plan,validator,policy)
    reader._recovery_pin,reader._recovery_resource_scope=RECOVERY,RESOURCE_SCOPE
    original_bind=reader.bind
    def bind():
        runtime,helpers,source_close,controller,worker=original_bind()
        callbacks=dict(_recovered_C0=reader._recovered_C0,
            _recovery_parent_summary=lambda meta,review,plan,manifest,receipt,child,result:parent_summary(meta,review,plan,manifest,receipt,child,result,validator,reader),
            _recovery_summary_gate=summary_gate,_recovery_resources=resources)
        vars(runtime).update(callbacks)
        text=Path(validator.CONTROLLER).read_text();corrected=validator.checker(text,worker,policy,True)
        actual=validator.definition(controller['source'],'verify_combined');original=validator.definition(text,'verify_combined')
        require(actual==original,'Current private controller verifier equals frozen failure provider before one accounting seam')
        controller['verify_combined']=corrected['verify_combined'];controller['packed_volume']=corrected['packed_volume']
        path=H/'sft31-current-attention-centered-BF16-training-resume-20261010-runtime-reader-v2.py'
        original=validator.definition(path.read_text(),'source_close')
        changed=base.change(original,[("receipt[\"exit_code\"] == 0 and not receipt.get(\"timed_out\")","_recovered_C0(receipt,None,meta,plan,manifest,review) and not receipt.get(\"timed_out\")")])
        scope={**source_close.__globals__,'_recovered_C0':reader._recovered_C0}
        exec(compile(changed,__file__+':exact_source_close_C0_exception_inverse','exec'),scope)
        reader._recovery_source_close_original=original;reader._recovery_source_close_source=changed
        reader._recovery_controller_original=actual;reader._recovery_controller_source=validator.definition(text,'verify_combined').replace(validator.BEFORE,validator.AFTER,1)
        return runtime,helpers,scope['source_close'],controller,worker
    reader.bind=bind
    return reader,provider
def failure_source(provider,base):
    return base.change(base.failure_source(provider),[('placement_original6_reader_failure_v1','exact_placement_postcheck_recovery_reader_failure_v1')])
def main():
    if '--run' not in sys.argv:print('{"default_off":true,"payload_bytes":0,"GPU_calls":0}');return
    reader,provider=load();base=reader._placement_base
    namespace={**vars(provider),'load':lambda:reader,'PREFIX':P,'FAILURE':H/(P+'reader-failure-v1.json')}
    exec(compile(failure_source(provider,base),__file__+':whole_retained_failure_wrapper_inverse','exec'),namespace);namespace['main']()
if __name__=='__main__':main()
