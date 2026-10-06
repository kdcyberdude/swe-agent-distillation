"""Original PP1 actor controls; explicit reviewed conditional-storage export reader."""
import ast
import copy
from types import FunctionType

import single5090_native_policy_actor_parent_v4 as _profile_actor_source
for name, value in _profile_actor_source.__dict__.items():
    if not name.startswith('__'): globals()[name] = value
for name, value in _profile_actor_source.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is _profile_actor_source.__dict__:
        bound = FunctionType(value.__code__, globals(), value.__name__, value.__defaults__, value.__closure__)
        bound.__kwdefaults__ = value.__kwdefaults__; globals()[name] = bound
import native_V6_short_CPU_cache_source_compatibility_v1 as updated
_profile_actor_worker = worker
_profile_actor_pins = source_pins


def source_pins():
    return {**_profile_actor_pins(), **updated.source_pins(), str(updated.PACKET.relative_to(ROOT)):sha(updated.PACKET)}


def worker(path):
    manifest = load(path)
    updated.profile_review(manifest['independent_profile_source_review'])
    assert all(manifest['source_sha256'].get(key) == value for key,value in updated.source_pins().items())
    return _profile_actor_worker(path)


_profile_actor_tree = copy.deepcopy(_profile_actor_source._tree_v4)
_profile_actor_changes = 0
for index,node in enumerate(_profile_actor_tree.body[0].body):
    if isinstance(node,ast.Assign) and ast.unparse(node).startswith('args = parser.parse_args('):
        _profile_actor_tree.body[0].body[index:index] = ast.parse("parser.add_argument('--profile-review', type=Path)\nparser.add_argument('--profile-review-sha')").body
        break
for index,node in enumerate(_profile_actor_tree.body[0].body):
    if isinstance(node,ast.Assign) and ast.unparse(node).startswith('resources = parent.resource_preflight('):
        _profile_actor_tree.body[0].body[index:index] = ast.parse("profile_review = spec(args.profile_review,args.profile_review_sha)\nupdated.profile_review(profile_review)\nmanifest['independent_profile_source_review'] = profile_review\nmanifest['source_sha256'].update(gate.pinned(profile_review))").body
        _profile_actor_changes += 1; break
assert _profile_actor_changes == 1, 'Exact original actor launch guard boundary required'
exec(compile(ast.fix_missing_locations(_profile_actor_tree),__file__,'exec'),globals())

if __name__ == '__main__': main()
