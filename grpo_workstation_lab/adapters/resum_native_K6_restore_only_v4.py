"""Thin current-geometry fresh restore; every original all6 state check."""
import ast
import copy
from types import FunctionType,SimpleNamespace

import resum_native_K6_restore_only_v3 as _current_geometry_restore_v3
for name,value in _current_geometry_restore_v3.__dict__.items():
    if not name.startswith('__'):globals()[name]=value
for name,value in _current_geometry_restore_v3.__dict__.items():
    if isinstance(value,FunctionType) and value.__globals__ is _current_geometry_restore_v3.__dict__:
        bound=FunctionType(value.__code__,globals(),value.__name__,value.__defaults__,value.__closure__)
        bound.__kwdefaults__=value.__kwdefaults__;globals()[name]=bound
import resum_grpo_training_native_value_v6_short_CPU_cache_v2 as learner
import native_V6_short_CPU_cache_source_compatibility_v2 as profile

SOURCE_RECORD=RESTORE_PACKET=profile.PACKET
gate=SimpleNamespace(**{**gate.__dict__,'source_pins':profile.source_pins})
_current_geometry_restore_run=copy.deepcopy(_current_geometry_restore_v3._restore_profile_run);_restore_binding_changes=0
for node in ast.walk(_current_geometry_restore_run):
    if isinstance(node,ast.Import):
        for alias in node.names:
            if alias.name=='resum_grpo_training_native_value_v6_short_CPU_cache_v1':
                alias.name='resum_grpo_training_native_value_v6_short_CPU_cache_v2';_restore_binding_changes+=1
require(_restore_binding_changes==1,'Only exact actual restore learner import may change')
exec(compile(ast.fix_missing_locations(_current_geometry_restore_run),__file__,'exec'),globals())

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--manifest',type=Path,required=True)
    run(parser.parse_args().manifest)
