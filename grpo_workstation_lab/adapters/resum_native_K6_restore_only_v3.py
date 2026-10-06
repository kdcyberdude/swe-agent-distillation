"""Fresh all6 V6 profile restore; original scoring and complete state checks."""
import ast
import copy
from types import FunctionType, SimpleNamespace

import resum_native_K6_restore_only_v2 as _profile_restore_source
for name,value in _profile_restore_source.__dict__.items():
    if not name.startswith('__'): globals()[name]=value
for name,value in _profile_restore_source.__dict__.items():
    if isinstance(value,FunctionType) and value.__globals__ is _profile_restore_source.__dict__:
        bound=FunctionType(value.__code__,globals(),value.__name__,value.__defaults__,value.__closure__)
        bound.__kwdefaults__=value.__kwdefaults__;globals()[name]=bound
import resum_grpo_training_native_value_v6_short_CPU_cache_v1 as learner
import native_V6_short_CPU_cache_source_compatibility_v1 as profile

SOURCE_RECORD=RESTORE_PACKET=profile.PACKET
gate=SimpleNamespace(**{**gate.__dict__,'source_pins':profile.source_pins})


def restore_source_gate(manifest):
    packet=native.checked(manifest['restore_CPU_candidate'])
    require(manifest['restore_CPU_candidate']=={'path':str(profile.PACKET),'sha256':profile.sha(profile.PACKET)}
        and packet['source_sha256']==profile.source_pins()
        and all(manifest['source_sha256'].get(key)==value for key,value in packet['source_sha256'].items()),
        'Exact reviewed profile restore source required before CUDA')
    profile.profile_review(manifest['independent_restore_source_review'])
    gate.current_model();gate.launch_review(manifest['independent_V6_source_review']);gate.first_cycle_gate(manifest['first_actual_cycle'])


_restore_profile_preflight=copy.deepcopy(_profile_restore_source._preflight_tree)
_restore_profile_changes=0
for node in ast.walk(_restore_profile_preflight):
    if isinstance(node,ast.Constant) and node.value=='resum_native_K6_restore_parent_v3':
        node.value='resum_native_K6_restore_parent_v4';_restore_profile_changes+=1
require(_restore_profile_changes==1,'Exact unchanged full6 restore manifest role required')
exec(compile(ast.fix_missing_locations(_restore_profile_preflight),__file__,'exec'),globals())
_profile_admitted_preflight=preflight


def preflight(path):
    import torch
    require(not torch.cuda.is_initialized(),'Profile restore admission must precede CUDA')
    result=_profile_admitted_preflight(path)
    require(not torch.cuda.is_initialized(),'CPU source/profile restore gate initialized CUDA')
    return result


def restore_mode(metadata):
    import torch
    require(not torch.cuda.is_initialized(),'Set restore flags before CUDA')
    cached=metadata['runtime_contract']['native_storage_selection']['whole_CPU_cache_enabled']
    if cached:
        os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
        torch.use_deterministic_algorithms(True,warn_only=False)
    else:
        require(not torch.are_deterministic_algorithms_enabled() and not torch.is_deterministic_algorithms_warn_only_enabled()
            and os.environ.get('CUBLAS_WORKSPACE_CONFIG') is None,'Restore fallback requires original flags')


_restore_profile_run=copy.deepcopy(_profile_restore_source._run_tree)
_restore_profile_run_changes={'import':0,'mode':0}
for node in ast.walk(_restore_profile_run):
    if isinstance(node,ast.Import):
        for alias in node.names:
            if alias.name=='resum_grpo_training_native_value_v6':
                alias.name='resum_grpo_training_native_value_v6_short_CPU_cache_v1';_restore_profile_run_changes['import']+=1
for index,node in enumerate(_restore_profile_run.body[0].body):
    if isinstance(node,ast.Assign) and ast.unparse(node.value)=='preflight(path)':
        _restore_profile_run.body[0].body.insert(index+1,ast.parse('restore_mode(metadata)').body[0])
        _restore_profile_run_changes['mode']+=1;break
require(_restore_profile_run_changes=={'import':1,'mode':1},'Only profile reader/mode may change original restore mechanics')
exec(compile(ast.fix_missing_locations(_restore_profile_run),__file__,'exec'),globals())

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--manifest',type=Path,required=True)
    run(parser.parse_args().manifest)
