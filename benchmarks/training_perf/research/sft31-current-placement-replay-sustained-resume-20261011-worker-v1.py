"""Held sustained Arm A; one frozen joint factory and coordinated elapsed-time loop."""
import ast,hashlib,importlib.util
from copy import deepcopy
from pathlib import Path
from types import FunctionType,SimpleNamespace
HERE=Path(__file__).resolve().parent
PRIOR_PREFIX='sft31-current-placement-replay-combined-resume-20261011-'
NEW='sft31-current-placement-replay-sustained-resume-20261011-'
def pinned_module(path,digest,name):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:raise ValueError('Exact source provider '+str(path))
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
_prior=pinned_module(HERE/(PRIOR_PREFIX+'worker-v1.py'),'60549f9ed712e888d4d6865cb33f67160d3008c48d4b2e91b9693ea948bc2cd5','sustained_exact_original_six_worker')
OLD,CAC,PLACEMENT=_prior.OLD,_prior.CAC,_prior.PLACEMENT
_ready,_placement,_place_path=_prior._ready,_prior._placement,_prior._place_path
PLACE_FIELDS,CACHE_FIELDS,NEW_FIELDS=_prior.PLACE_FIELDS,_prior.CACHE_FIELDS,_prior.NEW_FIELDS
_cache_refs,_cache_binding=_prior._cache_refs,_prior._cache_binding
_mount_refs,_mount_pinned,validate_mount_transition=_prior._mount_refs,_prior._mount_pinned,_prior.validate_mount_transition
POLICY_REF,grouped_sources=_prior.POLICY_REF,_prior.grouped_sources
require,sha,read=_prior.require,_prior.sha,_prior.read
PRIOR_PREP=HERE/(OLD+'prepare-sustained-v4.json')
PRIOR_PREP_SHA='5fe03b0d6de2818f9ac53913fe5866a09dbd7a3b496b0f5b2643eff810934bc4'
def definition(path,name):
    text=Path(path).read_text();node=next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name==name)
    return ast.get_source_segment(text,node)
def change(source,changes,label):
    rendered=_ready.seams.change(source,changes);inverse=rendered
    for before,after in reversed(changes):inverse=inverse.replace(after,before,1)
    require(inverse==source,'Whole '+label+' inverse');return rendered
def cache_count_contract():
    return dict(actual_productive_updates=None,max_updates=512,formula='cache_counts(actualN)',
        misses='240*(N+1)',hits='240*(N+1)',actual_equal_checks='480*(N+1)',
        cached_grouped_pairs='120*(N+1)',native_logical_slices_avoided='240*(N+1)',
        full_group_GEMMs='120*(N+1)',sibling_hits='120*(N+1)',private_VJPs='700*(N+1)',
        max_retained_bytes_per_rank=11333468160)
_cache_count_original=definition(HERE/(CAC+'worker-v2.py'),'cache_counts')
_cache_count_source=change(_cache_count_original,(('1<=updates<=6','1<=updates<=512'),
    ('Only original-six bounded cache learner','Only bounded sustained cache learner')),'cache count')
exec(compile(_cache_count_source,__file__+':bounded_dynamic_cache_counts','exec'),globals())
_cache_guard_original=definition(HERE/(CAC+'worker-v2.py'),'validate_cache_transition')
_cache_guard_changes=(("['mode']=='integration'","['mode']=='sustained'"),('Cache learner original-six only','Cache learner coordinated sustained only'),
    ('prepare-integration-v4.json','prepare-sustained-v4.json'),
    ('45448ec94c84e1c4bd9358da57d144bca1076ebcf15602910c6e7013967df320',PRIOR_PREP_SHA),
    ("plan['expected_cache_counts']==cache_counts(6)","plan['expected_cache_counts']==cache_count_contract()"),
    ('Explicit cache earned fields and exact six-update cache counts','Explicit cache earned fields and bounded actual-N cache accounting'))
_cache_guard_source=change(_cache_guard_original,_cache_guard_changes,'protected sustained cache guard')
_cache_scope={**vars(_prior._cache),'cache_counts':cache_counts,'cache_count_contract':cache_count_contract}
exec(compile(_cache_guard_source,__file__+':exact_sustained_protected_cache_guard','exec'),_cache_scope)
_cache=SimpleNamespace(**{**vars(_prior._cache),'validate_cache_transition':_cache_scope['validate_cache_transition'],'cache_counts':cache_counts})
_place_guard_original=definition(_prior._place_worker,'validate_placement_transition')
_place_guard_source=change(_place_guard_original,(("['mode']=='integration'","['mode']=='sustained'"),
    ('Only exact original-six fixed placement/cohort opt-in','Only exact cyclic fixed placement/cohort opt-in')),'protected sustained placement guard')
_place_scope={**_prior._place_scope,'PRIOR_PREP':PRIOR_PREP,'PRIOR_PREP_SHA':PRIOR_PREP_SHA}
exec(compile(_place_guard_source,__file__+':exact_sustained_protected_placement_guard','exec'),_place_scope)
_validate_placement=_place_scope['validate_placement_transition']
placement_contract=_prior.placement_contract
def placement_prerequisites():
    refs=_prior.placement_prerequisites()
    refs['ReadyV4_PREP']=dict(path=str(PRIOR_PREP),bytes=196649,sha256=PRIOR_PREP_SHA)
    values={
        'combined_original6_observation':('closed-observation-v1.json',9311,'a19c1e46f89f3088bdba2fa3bd576b95ecb9999aa2a778317177cd1c71936b99'),
        'combined_original6_source':('reader-source-closure-v1.json',375765,'1024dfa95870668945ee1d64ab8596bf79d48e59e329973a6970fbce7f1b392c'),
        'combined_original6_runtime':('reader-runtime-closure-v1.json',98540,'e0b3bcd66ae042a00f11be6ec7856a9a2165021c7cc0adcb77dc7772a2b340ac'),
        'combined_original6_finite_gate':('reader-finite-gate-v1.json',5688,'8e7ea17e387d885b43680f974f1f69bea3c3b856340f30757b2586e640bcfed6')}
    refs.update({key:dict(path=str(HERE/(PRIOR_PREFIX+name)),bytes=size,sha256=digest) for key,(name,size,digest) in values.items()})
    return refs
validate_combined_transition=FunctionType(_prior.validate_combined_transition.__code__,globals(),'validate_combined_transition',_prior.validate_combined_transition.__defaults__)
_candidate_path=HERE/(NEW+'candidate-v1.py')
spec=importlib.util.spec_from_file_location('sustained_exact_cyclic_candidate',_candidate_path)
_candidate=importlib.util.module_from_spec(spec);spec.loader.exec_module(_candidate)
_placement=_candidate.placement
class PlacementRuntime(_ready.Runtime):
    def complete(self,step,row):
        require(row['placement_witness']==_placement.witness(_placement.prior.load_policy(),row['batch_index'],self.rank),
            'Exact selected example on every warm/Adam row')
        return super().complete(step,row)
_combined_build_route=FunctionType(_prior._combined_build_route.__code__,globals(),'_combined_build_route')
_original=_prior._source
CHANGES=(("PREFIX = '"+PRIOR_PREFIX+"'","PREFIX = '"+NEW+"'"),
    ("for mode in ('integration',)","for mode in ('integration', 'sustained')"))
_source=change(_original,CHANGES,'original-six joint worker identity')
_physical_name=__name__
try:
    __name__='private_sustained_combined_definitions_before_main'
    exec(compile(_source,__file__+':exact_combined_sustained_worker','exec'),globals())
finally:__name__=_physical_name
# The inherited actual sustained prerequisite resolves the already closed original-six cohort.
PREPS['integration']=HERE/(PRIOR_PREFIX+'prepare-integration-v1.json')
APS['integration']=HERE/(PRIOR_PREFIX+'admitted-integration-v1.json')
if __name__=='__main__':
    node=next(n for n in ast.parse(_source).body if isinstance(n,ast.If) and ast.unparse(n.test)=="__name__ == '__main__'")
    exec(compile(ast.Module(body=[node],type_ignores=[]),__file__+':physical_main_after_sustained_guards','exec'),globals())
