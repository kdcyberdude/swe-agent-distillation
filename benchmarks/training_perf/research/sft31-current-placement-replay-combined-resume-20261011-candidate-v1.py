"""Arm A: exact CAC binding with a single Ready factory and fixed-placement marker."""
import ast,hashlib,importlib.util
from pathlib import Path
from types import FunctionType
HERE=Path(__file__).resolve().parent
PLACEMENT='sft31-current-hardware-aware-placement-current-resume-20261011-'
PLACE=HERE/(PLACEMENT+'candidate-v1.py')
raw=PLACE.read_bytes()
if hashlib.sha256(raw).hexdigest()!='88ba5126a5003ad74a97c59b69fcae72aa7fab8f8f555dcdc15d6f757422e49a':raise ValueError('Frozen placement/witness provider')
spec=importlib.util.spec_from_file_location('private_combined_fixed_placement',PLACE)
placement=importlib.util.module_from_spec(spec);spec.loader.exec_module(placement)
require=placement.require

def marker(plan,rank,value):
    require(len(value)==4 and type(value[0]) is int and 0<=value[0]<=6,'Warm plus original Adam1..6 cache marker')
    repetition,index,batch_sha,tokens=value
    require(index==(0 if repetition==0 else repetition-1),'Original warm/reset/Adam batch order')
    policy=placement.prior.load_policy();witness=placement.witness(policy,index,rank)
    original=plan['original_corpus']['batches'][index];batch=policy['batches'][index]
    require(plan['hardware_aware_placement']['policy']['sha256']==placement.prior.POLICY_SHA256
        and batch_sha==witness['unchanged_global_batch_sha256']==original['sha256']
        and tokens==witness['input_tokens'] and type(tokens) is int
        and batch['global_input_tokens']==original['global_input_tokens']
        and batch['global_target_tokens']==original['global_target_tokens'],
        'Actual marker SHA/local T joins exact selected example and unchanged global objective')
    return witness

def binding_source(binding):
    original=ast.get_source_segment(Path(binding.__file__).read_text(),
        next(n for n in ast.parse(Path(binding.__file__).read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='build_route'))
    changes=(("    current = load(CURRENT, 'new_private_corrected_continuous_cache_route', CURRENT_SHA)","    current = _combined_ready"),
        ('    route = current.build_route(plan, output)','    route = _combined_base_factory(plan, output)'),
        ("            expected = plan['original_corpus']['batches'][batch]\n            require(marker == (repetition, batch, expected['sha256'],\n                    expected['per_rank'][route.runtime.rank]['input_tokens']),\n                    'Actual schedule SHA/local input count joins protected original corpus')",
         '            _combined_selected_marker(plan, route.runtime.rank, marker)'))
    changed=original
    for before,after in changes:
        require(changed.count(before)==1 and after not in changed,'One exact joint cache/factory seam')
        changed=changed.replace(before,after,1)
    inverse=changed
    for before,after in reversed(changes):inverse=inverse.replace(after,before,1)
    require(inverse==original,'Whole cache binding inverse: one factory and selected-example guard only')
    return original,changed,changes

def build_route(binding,ready,base_factory,plan,output):
    original,changed,changes=binding_source(binding)
    namespace={**vars(binding),'_combined_ready':ready,'_combined_base_factory':base_factory,'_combined_selected_marker':marker}
    exec(compile(changed,__file__+':exact_cache_factory_and_policy_marker_inverse','exec'),namespace)
    route=namespace['build_route'](plan,output)
    route.combined_binding_source=(original,changed,changes)
    previous=route.namespace['training_source']
    route.namespace['training_source']=lambda source,mode:placement.transform(previous(source,mode))
    for name,target in (('raw_outer_source','globals_'),('route_main_source','namespace')):
        old=route.namespace[name]
        anchor=target+'.update(_sustained_runtime=_sustained_runtime,_sustained_begin=_sustained_begin,_sustained_complete=_sustained_complete)'
        def bound(source,_old=old,_anchor=anchor,_target=target):
            return ready.seams.change(_old(source),((_anchor,_anchor+'\n    '+_target+'.update(_placement_route=_placement_route)'),))
        route.namespace[name]=bound
    route.namespace['_placement_route']=placement
    return route

if __name__=='__main__':print('{"default_off":true,"GPU_calls":0}')
