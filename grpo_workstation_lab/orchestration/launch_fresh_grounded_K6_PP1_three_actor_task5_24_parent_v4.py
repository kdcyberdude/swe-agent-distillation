"""Original214GiB fixedqueues and capture; explicit new export source reader."""
import ast
import copy
from types import FunctionType

import launch_fresh_grounded_K6_PP1_three_actor_task5_24_parent_v3 as _profile_collector_source
for name,value in _profile_collector_source.__dict__.items():
    if not name.startswith('__'): globals()[name] = value
for name,value in _profile_collector_source.__dict__.items():
    if isinstance(value,FunctionType) and value.__globals__ is _profile_collector_source.__dict__:
        bound=FunctionType(value.__code__,globals(),value.__name__,value.__defaults__,value.__closure__)
        bound.__kwdefaults__=value.__kwdefaults__;globals()[name]=bound
import native_V6_short_CPU_cache_source_compatibility_v1 as export_reader

# PACKET/RUNNER/ENTRY retain the372 source review, Docker6g and original parser.
_profile_collector_build = build
_profile_collector_bind = bind_live


def build(args,bundle):
    manifest = _profile_collector_build(args,bundle)
    manifest['independent_profile_source_review'] = args.profile_review
    return manifest


def bind_live(manifest,bundle_path):
    export_reader.profile_review(manifest['independent_profile_source_review'])
    pins=_profile_collector_bind(manifest,bundle_path)
    pins.update(export_reader.source_pins())
    pins[str(export_reader.PACKET.relative_to(ROOT))]=c.sha(export_reader.PACKET)
    pins.update(gate.pinned(manifest['independent_profile_source_review']))
    return pins


_profile_collector_tree=copy.deepcopy(_profile_collector_source._main_tree_v3)
_profile_collector_changes=0
for node in ast.walk(_profile_collector_tree):
    if isinstance(node,ast.Tuple) and ast.unparse(node)=="('first-cycle', 'launch-review', 'learner-review', 'single-launch-review', 'resource-review', 'validator-review')":
        node.elts.append(ast.Constant('profile-review'));_profile_collector_changes+=1
    if isinstance(node,ast.Tuple) and ast.unparse(node)=="('first_cycle', 'launch_review', 'learner_review', 'single_launch_review', 'resource_review', 'validator_review')":
        node.elts.append(ast.Constant('profile_review'));_profile_collector_changes+=1
assert _profile_collector_changes==2, 'Exact original collector review CLI required'
exec(compile(ast.fix_missing_locations(_profile_collector_tree),__file__,'exec'),globals())

if __name__ == '__main__':
    if sys.argv[1:]==['--cpu-updated-ready']: print(json.dumps(cpu_updated_ready(json.load(sys.stdin))),flush=True)
    else: main()
