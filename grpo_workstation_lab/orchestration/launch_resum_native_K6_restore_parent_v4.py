"""ROOT-only fresh all6 restore for the exact conditional-storage source profile."""
import ast
import copy
import inspect
from types import FunctionType

import launch_resum_native_K6_restore_parent_v3 as _profile_restore_parent_source
for name,value in _profile_restore_parent_source.__dict__.items():
    if not name.startswith('__'): globals()[name]=value
for name,value in _profile_restore_parent_source.__dict__.items():
    if isinstance(value,FunctionType) and value.__globals__ is _profile_restore_parent_source.__dict__:
        bound=FunctionType(value.__code__,globals(),value.__name__,value.__defaults__,value.__closure__)
        bound.__kwdefaults__=value.__kwdefaults__;globals()[name]=bound
import launch_resum_native_K6_update_parent_v5 as update
import resum_native_K6_restore_only_v3 as worker
import native_V6_short_CPU_cache_source_compatibility_v1 as profile

WORKER=Path(worker.__file__);PARENT_PACKET=profile.PACKET


def source_pins(): return dict(profile.source_pins())


_restore_profile_validate_tree=ast.parse(inspect.getsource(_profile_restore_parent_source.validate_manifest_without_writing))
_restore_profile_validate_changes=0
for node in ast.walk(_restore_profile_validate_tree):
    if isinstance(node,ast.Constant) and isinstance(node.value,str) and 'import resum_native_K6_restore_only_v2 as restore' in node.value:
        node.value=node.value.replace('import resum_native_K6_restore_only_v2 as restore','import resum_native_K6_restore_only_v3 as restore')
        _restore_profile_validate_changes+=1
c.require(_restore_profile_validate_changes==1,'Exact original isolated CPU restore preflight required')
exec(compile(ast.fix_missing_locations(_restore_profile_validate_tree),__file__,'exec'),globals())


_restore_profile_build_tree=ast.parse(inspect.getsource(_profile_restore_parent_source.build))
_restore_profile_build_tree.body[0].name='_profile_restore_build'
_restore_profile_build_changes={'kind':0,'review':0,'packet':0,'review_gate':0}
for node in ast.walk(_restore_profile_build_tree):
    if isinstance(node,ast.Constant) and node.value=='resum_native_K6_restore_parent_v3':
        node.value='resum_native_K6_restore_parent_v4';_restore_profile_build_changes['kind']+=1
    if isinstance(node,ast.Constant) and node.value=='resum_native_K6_V6_restore_v1_CPU_candidate':
        node.value=profile.PACKET_KIND;_restore_profile_build_changes['packet']+=1
for index,node in enumerate(_restore_profile_build_tree.body[0].body):
    if isinstance(node,ast.Assign) and ast.unparse(node).startswith('review = worker.native.checked('):
        _restore_profile_build_tree.body[0].body[index]=ast.parse('review=profile.profile_review(args.restore_review)').body[0]
        _restore_profile_build_changes['review']+=1
    if isinstance(node,ast.Expr) and isinstance(node.value,ast.Call) and 'Independent exact restore source review required' in ast.unparse(node):
        _restore_profile_build_tree.body[0].body[index]=ast.parse("c.require(review['source_sha256']==pins,'Exact new storage/restore source profile review required')").body[0]
        _restore_profile_build_changes['review_gate']+=1
c.require(_restore_profile_build_changes==dict.fromkeys(_restore_profile_build_changes,1),'Exact original restore packet/review boundaries required')
exec(compile(ast.fix_missing_locations(_restore_profile_build_tree),__file__,'exec'),globals())


_profile_restore_actual_inputs=actual_inputs

def actual_inputs(export,pins):
    prepared,provenance=_profile_restore_actual_inputs(export,pins)
    metadata=c.load(export/'training_state.json')
    profile.verify_profile_completion(export,metadata)
    for rank in range(6):
        path=export.parent/('short_CPU_cache_profile_rank%d_completion_v1.json'%rank)
        pins[str(path.relative_to(R))]=p.sha(path)
    return prepared,provenance


def build(args):
    manifest,ready=_profile_restore_build(args)
    if manifest is None:return manifest,ready
    manifest['native_storage_profile']=profile.PROFILE
    manifest['restoration_CPU_cache_scope']='one_current_layer'
    metadata=c.load(Path(manifest['update_dir'])/'training_state.json')
    if metadata['runtime_contract']['native_storage_selection']['whole_CPU_cache_enabled']:
        command=manifest['command'];command.insert(command.index(str(R/'benchmarks/.venv/bin/torchrun')),'CUBLAS_WORKSPACE_CONFIG=:4096:8')
    return manifest,ready

if __name__=='__main__':main()
