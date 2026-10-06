"""Identical V6 training/storage; select only exact earned current geometry."""
import ast
import copy
from types import FunctionType

import resum_grpo_training_native_value_v6_short_CPU_cache_v1 as _current_geometry_learner_v1
for name,value in _current_geometry_learner_v1.__dict__.items():
    if not name.startswith('__'):globals()[name]=value
for name,value in _current_geometry_learner_v1.__dict__.items():
    if isinstance(value,FunctionType) and value.__globals__ is _current_geometry_learner_v1.__dict__:
        bound=FunctionType(value.__code__,globals(),value.__name__,value.__defaults__,value.__closure__)
        bound.__kwdefaults__=value.__kwdefaults__;globals()[name]=bound
import native_V6_short_CPU_cache_source_compatibility_v2 as profile

SOURCE_RECORD=profile.PACKET
_storage_generator=_current_geometry_learner_v1.storage_scope.__wrapped__
_bound_storage_generator=FunctionType(_storage_generator.__code__,globals(),_storage_generator.__name__,
    _storage_generator.__defaults__,_storage_generator.__closure__)
_bound_storage_generator.__kwdefaults__=_storage_generator.__kwdefaults__
storage_scope=contextmanager(_bound_storage_generator)


def selection(args):
    records=plain_json.loads(args.rollouts.read_text())
    maximum=max(len(row['input_ids']) for item in records for row in item['segments'])
    actions=max(sum(row['action_mask']) for item in records for row in item['segments'])
    spec=getattr(args,'cache_qualification',None)
    policy={'version':args.policy_version,'checkpoint':records[0]['policy_checkpoint']}
    eligible=maximum<=profile.MAX_COMBINED and actions<=profile.MAX_ACTIONS and spec is not None
    if eligible:eligible=profile.qualified_state_available(spec,policy,profile.group_links(args))
    if eligible:
        qualified=profile.qualification_gate(spec)
        eligible=maximum<=qualified['maximum_combined_tokens'] and actions<=qualified['maximum_action_tokens']
    return {'profile':profile.PROFILE,'whole_CPU_cache_enabled':eligible,'short_local_head8_enabled':eligible,
        'effective_attention_backend':'gemma_short_local_head8_attention_v1' if eligible else 'gemma_tiled_efficient_training_v8',
        'maximum_combined_tokens':maximum,'maximum_action_tokens':actions,
        'effective_CPU_cache_limit_bytes':profile.FULL_CPU_BYTES if eligible else profile.ORIGINAL_CPU_BYTES,
        'effective_CPU_cache_scope':'whole_checkpoint_until_before_sole_step' if eligible else 'one_current_layer',
        'strict_COMMON_deterministic_algorithms':eligible,'strict_COMMON_warn_only':False,
        'CUBLAS_WORKSPACE_CONFIG':':4096:8' if eligible else None,'actual_cache_qualification':spec if eligible else None}


_current_geometry_cli=copy.deepcopy(_current_geometry_learner_v1._profile_cli_tree)
exec(compile(ast.fix_missing_locations(_current_geometry_cli),__file__,'exec'),globals())

if __name__=='__main__':main()
