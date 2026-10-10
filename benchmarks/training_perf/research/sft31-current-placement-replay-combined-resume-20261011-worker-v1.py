"""Default-off Arm A: one ReadyV4 factory, fixed placement and exact-input replay."""
import ast,hashlib,importlib.util
from copy import deepcopy
from pathlib import Path
from types import FunctionType
HERE=Path(__file__).resolve().parent
OLD='sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-ready-fix-'
CAC='sft31-current-gate-up-base-cache-resume-20261010-'
PLACEMENT='sft31-current-hardware-aware-placement-current-resume-20261011-'
NEW='sft31-current-placement-replay-combined-resume-20261011-'
def pinned_module(path,digest,name):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:raise ValueError('Exact source provider '+str(path))
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
_cache=pinned_module(HERE/(CAC+'worker-v4.py'),'f038e64dfc5f970ed6ed74ffe0f8b21d3c397f40eb266c47af720573fd14fc28','combined_exact_CAC_V4')
_ready=_cache._ready
_candidate_path=HERE/(NEW+'candidate-v1.py')
spec=importlib.util.spec_from_file_location('combined_candidate_source',_candidate_path)
_candidate=importlib.util.module_from_spec(spec);spec.loader.exec_module(_candidate)
_placement=_candidate.placement
_place_path=_candidate.PLACE
PRIOR_PREP=HERE/(OLD+'prepare-integration-v4.json')
PRIOR_PREP_SHA='45448ec94c84e1c4bd9358da57d144bca1076ebcf15602910c6e7013967df320'
POLICY_REF=dict(path=str(_placement.prior.POLICY),bytes=_placement.prior.POLICY_BYTES,sha256=_placement.prior.POLICY_SHA256)
PLACE_FIELDS={'hardware_aware_placement','placement_prerequisites'}
CACHE_FIELDS=set(_cache._CACHE_NEW_FIELDS)
NEW_FIELDS=PLACE_FIELDS|CACHE_FIELDS
_cache_refs=_cache._cache_refs
_cache_binding=_cache._cache_binding
validate_mount_transition=_ready.validate_mount_transition
_mount_refs,_mount_pinned=_ready._mount_refs,_ready._mount_pinned
cache_counts=_cache.cache_counts
grouped_sources=_cache.grouped_sources
# Extract only exact metadata guards; importing the placement worker would construct a second Ready provider.
_place_worker=HERE/(PLACEMENT+'worker-v1.py')
_place_raw=_place_worker.read_bytes()
if hashlib.sha256(_place_raw).hexdigest()!='0be472b991a1a0108e7f9acb7deac09fa11768815db274e58a20ce7d16a82eb6':raise ValueError('Exact placement guards')
_place_source=_place_raw.decode()
_place_nodes=[n for n in ast.parse(_place_source).body if isinstance(n,ast.FunctionDef) and n.name in ('placement_contract','validate_placement_transition')]
_place_scope={**vars(_cache),'_placement':_placement,'_place_path':_place_path,'PRIOR_PREP':PRIOR_PREP,
    'PRIOR_PREP_SHA':PRIOR_PREP_SHA,'POLICY_REF':POLICY_REF,'NEW_FIELDS':frozenset(PLACE_FIELDS)}
exec(compile(ast.Module(body=_place_nodes,type_ignores=[]),str(_place_worker)+':exact_guards_only_no_second_Ready','exec'),_place_scope)
placement_contract=_place_scope['placement_contract']
_validate_placement=_place_scope['validate_placement_transition']

def placement_prerequisites():
    recovery='sft31-current-placement-postcheck-recovery-resume-20261011-'
    values={
        'ReadyV4_PREP':(OLD+'prepare-integration-v4.json',196782,PRIOR_PREP_SHA),
        'policy':(_placement.prior.POLICY.name,27495,_placement.prior.POLICY_SHA256),
        'design':('sft31-current-placement-replay-combination-resume-20261011-design-v1.md',7689,'20e4dc3d0f7dfbd09e7b889b30de44a09e30db8f6a192858366db5fb44b5e2ac'),
        'placement_PREP':(PLACEMENT+'prepare-integration-v1.json',205620,'a7d6f5b85760922fa442fe6982cfc0bec17f66f7ce58ac05d68357cd9904bd6a'),
        'placement_source_review':(PLACEMENT+'independent-review-v1.json',167405,'58faa13b2b08518f0bcf383b0f2409143f1c7b7f34095ace3497605783e9c6ef'),
        'CAC_PREP':(CAC+'prepare-integration-v4.json',206305,'50e8ea95cecee9bd9b289a60d2283f9968ca1041183c7a2fd03262d6e61b8541'),
        'CAC_source_review':(CAC+'independent-learner-review-v4-complete-provider-map-v1.json',42075,'1efa1f2b792319b5ba64bd5a42417fea1e7f222fa3855471eda71f90cac62196'),
        'CAC_closed_observation':(CAC+'closed-observation-v1.json',16001,'6ef17a2eb811da0f3dc01292e48e5f7040a9ad3bb70f9ef8d62ec3fd54ad0935'),
        'CAC_runtime':(CAC+'actual-runtime-closure-v2.json',99516,'6a389c293c578aef19fe77ebfe7f5ab89f2ee40b340aec2aac73695db4316458'),
        'CAC_finite':(CAC+'actual-finite-closure-v2.json',1265531,'031be4b4f8671223542e440a497859990d02a51854b0daf5bc195538cac21dcc'),
        'placement_closed_source':(recovery+'reader-source-closure-v1.json',351659,'4b442b42dd1b8ab1feb9b00286aa8ee080cc6eaf50983fea40ccea202c52ee2a'),
        'placement_closed_runtime':(recovery+'reader-runtime-closure-v1.json',96284,'a1690270dd73b4bd1dcd225443458236a025597f0a71b346627e8cd046d2ce86'),
        'placement_finite_gate':(recovery+'reader-finite-gate-v1.json',6180,'b2cb099c88e53c8160ccd514e69a4fd1cbf83cab616d67b15ae4d1110c969fad')}
    return {key:dict(path=str(HERE/name),bytes=size,sha256=digest) for key,(name,size,digest) in values.items()}

def validate_combined_transition(plan,earned=None,review=None):
    require(plan['placement_prerequisites']['ReadyV4_PREP']==dict(path=str(PRIOR_PREP),bytes=PRIOR_PREP.stat().st_size,sha256=PRIOR_PREP_SHA)
        and plan['placement_prerequisites']['policy']==POLICY_REF,'Exact base and selected policy')
    refs=plan['placement_prerequisites']
    require(refs==placement_prerequisites(),'Exact frozen Arm A source and historical closure identities')
    for key in ('design','placement_PREP','placement_source_review','CAC_PREP','CAC_source_review','CAC_closed_observation'):
        ref=refs[key];require(Path(ref['path']).stat().st_size==ref['bytes'] and sha(ref['path'])==ref['sha256'],'Exact source/closed-observation prerequisite '+key)
    # Historical actual closure refs are reviewed metadata identities, never reopened here.
    require(refs['CAC_runtime']['sha256']=='6a389c293c578aef19fe77ebfe7f5ab89f2ee40b340aec2aac73695db4316458'
        and refs['CAC_finite']['sha256']=='031be4b4f8671223542e440a497859990d02a51854b0daf5bc195538cac21dcc','Frozen successful CAC closure identities')
    cache_plan=deepcopy(plan)
    for key in PLACE_FIELDS:cache_plan.pop(key)
    cache_plan['declared_earned_field_changes']=sorted(set(plan['declared_earned_field_changes'])-PLACE_FIELDS)
    _cache.validate_cache_transition(cache_plan,earned,review)
    place_plan=deepcopy(plan)
    for key in CACHE_FIELDS:place_plan.pop(key)
    place_plan['declared_earned_field_changes']=sorted(set(plan['declared_earned_field_changes'])-CACHE_FIELDS)
    place_plan['placement_prerequisites']={key:refs[key] for key in ('ReadyV4_PREP','policy')}
    place_review=None if review is None else {**review,'placement_prerequisites':place_plan['placement_prerequisites']}
    _validate_placement(place_plan,earned,place_review)
    if review is not None:require(review['placement_prerequisites']==refs,'Published root review binds full combined prerequisites')

class PlacementRuntime(_ready.Runtime):
    def complete(self,step,row):
        require(row['placement_witness']==_placement.witness(_placement.prior.load_policy(),row['batch_index'],self.rank),
            'Exact selected example on every warm/Adam row')
        return super().complete(step,row)

def _combined_build_route(plan,output):
    validate_combined_transition(plan)
    namespace={**_ready.build_route.__globals__,'Runtime':PlacementRuntime,'ENTRY':ENTRY,'AP':AP,'PREP':PREP,'admission':admission}
    base_factory=FunctionType(_ready.build_route.__code__,namespace,'build_route')
    route=_candidate.build_route(_cache_binding,_ready,base_factory,plan,output)
    helper,reuse,helper_source,reuse_source=grouped_sources()
    reuse_module=compile_module(reuse_source,reuse,'private_combined_cache_pair_witness')
    helper_module=compile_module(helper_source,helper,'private_combined_grouped_MLP_lifecycle',{'_cache_grouped_reuse':reuse_module})
    gpu=route.route.worker.base
    scope=gpu._original_raw_route_context.__wrapped__.__globals__
    original_load=scope['load']
    require(Path(scope['BINDING'])==helper,'Actual selected grouped helper path')
    def private_load(path,name):return helper_module if Path(path)==helper else original_load(path,name)
    scope['load']=private_load
    route.namespace.update(admission=admission,AP=AP,PREP=PREP,__file__=str(ENTRY))
    route.namespace['queued_leases']=FunctionType(route.namespace['queued_leases'].__code__,route.namespace,'queued_leases')
    route.run=FunctionType(route.route.run.__code__,route.namespace,'run')
    route.grouped_cache_helper,route.grouped_cache_reuse=helper_module,reuse_module
    return route

_original=_ready._ready_source
node=next(n for n in ast.parse(_original).body if isinstance(n,ast.FunctionDef) and n.name=='build_route')
build_source=ast.get_source_segment(_original,node)
CHANGES=(("PREFIX = '"+OLD+"'","PREFIX = '"+NEW+"'"),
    ("f'prepare-{mode}-v4.json'","f'prepare-{mode}-v1.json'"),("f'admitted-{mode}-v4.json'","f'admitted-{mode}-v1.json'"),
    ("PREFIX + 'controller-v4.py'","PREFIX + 'controller-v1.py'"),("for mode in ('integration', 'sustained')","for mode in ('integration',)"),
    ("'checkpoint_identity', 'checkpoint_mount_prerequisites'))","'checkpoint_identity', 'checkpoint_mount_prerequisites', 'hardware_aware_placement', 'placement_prerequisites', 'gate_up_base_cache', 'gate_up_cache_prerequisites', 'expected_cache_counts'))"),
    (build_source,'build_route=_combined_build_route'),
    ("'centered_attention', 'fused_attention', 'two_buffer_prefetch'}","'centered_attention', 'fused_attention', 'two_buffer_prefetch', 'hardware_aware_placement', 'gate_up_base_cache'}"),
    ('"for key in (\'layer_sharded_binding\', \'inner_mlp_replay\', \'centered_attention\', \'fused_attention\', \'two_buffer_prefetch\'):"',
     '"for key in (\'layer_sharded_binding\', \'inner_mlp_replay\', \'centered_attention\', \'fused_attention\', \'two_buffer_prefetch\', \'hardware_aware_placement\', \'gate_up_base_cache\'):"'),
    ("    refs = plan['combined_actual_prerequisites']","    validate_combined_transition(plan,earned,review)\n    refs = plan['combined_actual_prerequisites']"))
_source=_ready.seams.change(_original,CHANGES);_inverse=_source
for before,after in reversed(CHANGES):_inverse=_inverse.replace(after,before,1)
if _inverse!=_original:raise ValueError('Whole Ready worker inverse; only five earned fields and exact joint route')
_physical_name=__name__
try:
    __name__='private_combined_definitions_before_main'
    exec(compile(_source,__file__+':whole_Ready_placement_replay_inverse','exec'),globals())
finally:__name__=_physical_name
if __name__=='__main__':
    node=next(n for n in ast.parse(_source).body if isinstance(n,ast.If) and ast.unparse(n.test)=="__name__ == '__main__'")
    exec(compile(ast.Module(body=[node],type_ignores=[]),__file__+':physical_main_after_joint_definitions','exec'),globals())
