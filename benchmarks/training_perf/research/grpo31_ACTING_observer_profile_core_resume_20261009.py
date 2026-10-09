"""Fresh diagnostic authority; original PP1 math/owners and reduced600s cap."""
import ast
import hashlib
from pathlib import Path
from types import FunctionType

import grpo31_actor_gpu5_core_resume_20261008 as original

PLAN = Path(__file__).with_name('grpo31-ACTING-observer-profile-source-packet-v2.json')
namespace = dict(original.__dict__, PLAN=PLAN)
for name, function in original.__dict__.items():
    if isinstance(function, FunctionType) and function.__globals__ is original.__dict__:
        clone = FunctionType(function.__code__, namespace, function.__name__,
            function.__defaults__, function.__closure__)
        clone.__kwdefaults__ = function.__kwdefaults__
        namespace[name] = clone
old = namespace['_preflight']
constants = old.__code__.co_consts
if constants.count(840) != 1:
    raise ValueError('Exactly one original service deadline check required')
code = old.__code__.replace(co_consts=tuple(600 if value == 840 else value for value in constants))
if code.replace(co_consts=constants) != old.__code__:
    raise ValueError('Original authority inverse failed')
namespace['_preflight'] = FunctionType(code, namespace, old.__name__, old.__defaults__, old.__closure__)
globals().update({name:value for name,value in namespace.items() if not name.startswith('__')})
_startup = namespace['actor_startup_tree']


def actor_startup_tree():
    tree, path, routes = _startup()
    # BASE control uses the unchanged head installer. Other fixed modes route
    # only that install import; updated-policy branch remains untouched.
    import os
    manifest = read(os.environ['GRPO31_CURRENT_DIAGNOSTIC_MANIFEST'])
    mode = manifest['acting_observer_profile_mode']
    changed = 0
    if mode != 'original_control':
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == 'native_current_head_capture_v1':
                node.module = 'grpo31_ACTING_observer_profile_ranges_resume_20261009'
                changed += 1
        if changed != 1:
            raise ValueError('Exactly one BASE install_head routing import required')
    return ast.fix_missing_locations(tree), path, {**routes, 'timing_BASE_install_import':changed}
