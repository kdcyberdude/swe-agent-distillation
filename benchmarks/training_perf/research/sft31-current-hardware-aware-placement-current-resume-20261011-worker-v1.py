"""Held ReadyV4 original-six placement successor; no arithmetic changes."""
import ast,hashlib,importlib.util
from copy import deepcopy
from pathlib import Path
_h=Path(__file__).resolve().parent
OLD='sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-ready-fix-'
NEW='sft31-current-hardware-aware-placement-current-resume-20261011-'
def _pinned_module(path,expected,name):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:raise ValueError('Exact source provider '+str(path))
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
_ready=_pinned_module(_h/(OLD+'worker-v4.py'),'bc585bb093fcb2146c28e7a6a8a7832a9a14c560a0cd23555e7736a9bc60b645','exact_placement_ReadyV4')
_place_path=_h/(NEW+'candidate-v1.py')
# Candidate pin is earned by the current protected preparation registry and fresh source review.
_spec=importlib.util.spec_from_file_location('private_current_placement',_place_path)
_placement=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(_placement)
validate_mount_transition=_ready.validate_mount_transition
_mount_refs,_mount_pinned=_ready._mount_refs,_ready._mount_pinned
NEW_FIELDS=frozenset(('hardware_aware_placement','placement_prerequisites'))
PRIOR_PREP=_h/(OLD+'prepare-integration-v4.json')
PRIOR_PREP_SHA='45448ec94c84e1c4bd9358da57d144bca1076ebcf15602910c6e7013967df320'
POLICY_REF=dict(path=str(_placement.prior.POLICY),bytes=_placement.prior.POLICY_BYTES,sha256=_placement.prior.POLICY_SHA256)
def placement_contract(admitted=False):
    policy=_placement.prior.load_policy()
    return dict(root_admitted=admitted,source_review_passed=admitted,policy=POLICY_REF,
        orders=[b['order_by_rank'] for b in policy['batches']],numerical_cohort=_placement.COHORT,
        whole_examples_only=True,global_batch_membership_unchanged=True,global_supervised_normalization_unchanged=True,
        original_rank_state_seed_checkpoint_Adam_preserved=True)
def validate_placement_transition(plan,earned=None,review=None):
    require(sha(PRIOR_PREP)==PRIOR_PREP_SHA,'Frozen protected current ReadyV4 preparation')
    prior=read(PRIOR_PREP)
    require(plan['sustained_runtime']['mode']=='integration' and plan['hardware_aware_placement']==placement_contract(not plan['default_off']),
        'Only exact original-six fixed placement/cohort opt-in')
    require(plan['placement_prerequisites']==dict(ReadyV4_PREP=dict(path=str(PRIOR_PREP),bytes=PRIOR_PREP.stat().st_size,sha256=PRIOR_PREP_SHA),policy=POLICY_REF),
        'Exact current Ready and placement prerequisites')
    allowed={'schema','prepared_utc','job_label','source_check','source_preparation_verification','source_sha256','root_binding','held_commands','future_queue_schema',
        'declared_earned_field_changes','default_off','dispatch_allowed','hold_reason','root_source_admission',
        'layer_sharded_binding','inner_mlp_replay','centered_attention','fused_attention','two_buffer_prefetch'}|set(NEW_FIELDS)
    require(set(plan)<=set(prior)|set(NEW_FIELDS)|{'root_source_admission'} and all(plan[key]==value for key,value in prior.items() if key not in allowed),
        'Original corpus/global objective/initializer/Adam/checkpoint/seed/budget/math exact')
    require(set(plan['declared_earned_field_changes'])==set(prior['declared_earned_field_changes'])|set(NEW_FIELDS),'Explicit two earned placement fields')
    flags=dict(root_admitted=True,source_review_passed=True)
    for key in ('layer_sharded_binding','inner_mlp_replay','centered_attention','fused_attention','two_buffer_prefetch'):
        require(plan[key]==(prior[key] if plan['default_off'] else {**prior[key],**flags}),'Existing switches only root opt-in flags')
    if review is not None:
        require(review['placement_prerequisites']==plan['placement_prerequisites'],'Actual published review placement prerequisites')
        for path in (_place_path,_placement.ROUTE,_placement.prior.POLICY):require(review['reviewed_source_sha256'][str(path)]==sha(path),'Reviewed exact imported placement source')
class PlacementRuntime(_ready.Runtime):
    def complete(self,step,row):
        require(row['placement_witness']==_placement.witness(_placement.prior.load_policy(),row['batch_index'],self.rank),
            'Exact rank-specific whole-example/token/suffix selection on every warm/productive row')
        return super().complete(step,row)
def _placement_build_route(plan,output):
    validate_placement_transition(plan)
    namespace={**_ready.build_route.__globals__,'Runtime':PlacementRuntime,'ENTRY':ENTRY,'AP':AP,'PREP':PREP,'admission':admission}
    route=FunctionType(_ready.build_route.__code__,namespace,'build_route')(plan,output)
    prior_tensor=route.namespace['training_source']
    route.namespace['training_source']=lambda source,mode:_placement.transform(prior_tensor(source,mode))
    for name,target in (('raw_outer_source','globals_'),('route_main_source','namespace')):
        original=route.namespace[name]
        anchor=target+'.update(_sustained_runtime=_sustained_runtime,_sustained_begin=_sustained_begin,_sustained_complete=_sustained_complete)'
        def bind(source,_original=original,_anchor=anchor,_target=target):
            return seams.change(_original(source),((_anchor,_anchor+'\n    '+_target+'.update(_placement_route=_placement_route)'),))
        route.namespace[name]=bind
    route.namespace['_placement_route']=_placement
    route.namespace['__file__']=str(ENTRY)
    route.namespace['queued_leases']=FunctionType(route.namespace['queued_leases'].__code__,route.namespace,'queued_leases')
    route.run=FunctionType(route.route.run.__code__,route.namespace,'run')
    return route
_original=_ready._ready_source
_build=next(n for n in ast.parse(_original).body if isinstance(n,ast.FunctionDef) and n.name=='build_route')
_build_source=ast.get_source_segment(_original,_build)
CHANGES=(("PREFIX = '"+OLD+"'","PREFIX = '"+NEW+"'"),
 ("f'prepare-{mode}-v4.json'","f'prepare-{mode}-v1.json'"),("f'admitted-{mode}-v4.json'","f'admitted-{mode}-v1.json'"),
 ("PREFIX + 'controller-v4.py'","PREFIX + 'controller-v1.py'"),("for mode in ('integration', 'sustained')","for mode in ('integration',)"),
 ("'checkpoint_identity', 'checkpoint_mount_prerequisites'))","'checkpoint_identity', 'checkpoint_mount_prerequisites', 'hardware_aware_placement', 'placement_prerequisites'))"),
 (_build_source,'build_route=_placement_build_route'),
 ("'centered_attention', 'fused_attention', 'two_buffer_prefetch'}", "'centered_attention', 'fused_attention', 'two_buffer_prefetch', 'hardware_aware_placement'}"),
 ('"for key in (\'layer_sharded_binding\', \'inner_mlp_replay\', \'centered_attention\', \'fused_attention\', \'two_buffer_prefetch\'):"',
  '"for key in (\'layer_sharded_binding\', \'inner_mlp_replay\', \'centered_attention\', \'fused_attention\', \'two_buffer_prefetch\', \'hardware_aware_placement\'):"'),
 ("    refs = plan['combined_actual_prerequisites']","    validate_placement_transition(plan,earned,review)\n    refs = plan['combined_actual_prerequisites']"))
_source=_ready.seams.change(_original,CHANGES)
_inverse=_source
for before,after in reversed(CHANGES):_inverse=_inverse.replace(after,before,1)
if _inverse!=_original:raise ValueError('Whole ReadyV4 source/entry/admission inverse')
_name=__name__
try:
    __name__='private_placement_definitions_before_physical_main'
    exec(compile(_source,__file__+':whole_ReadyV4_placement_inverse','exec'),globals())
finally:__name__=_name
if __name__=='__main__':
    _main=next(n for n in ast.parse(_source).body if isinstance(n,ast.If) and ast.unparse(n.test)=="__name__ == '__main__'")
    exec(compile(ast.Module(body=[_main],type_ignores=[]),__file__+':physical_main_after_complete_placement_definitions','exec'),globals())
