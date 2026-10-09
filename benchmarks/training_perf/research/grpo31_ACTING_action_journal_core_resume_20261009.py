"""Fresh pair authority; original core and math, only BASE installer routed."""
import ast
import os
from pathlib import Path
from types import FunctionType
import grpo31_ACTING_observer_profile_core_resume_20261009 as prior

PLAN = Path(__file__).with_name('grpo31-ACTING-action-journal-source-packet-v1.json')
namespace = dict(prior.namespace, PLAN=PLAN)
for name, function in prior.namespace.items():
    if isinstance(function, FunctionType) and function.__globals__ is prior.namespace:
        clone = FunctionType(function.__code__, namespace, function.__name__, function.__defaults__, function.__closure__)
        clone.__kwdefaults__ = function.__kwdefaults__; namespace[name] = clone
globals().update({name:value for name,value in namespace.items() if not name.startswith('__')})
_startup = namespace['actor_startup_tree']


def actor_startup_tree():
    tree, path, routes = _startup()
    mode = read(os.environ['GRPO31_CURRENT_DIAGNOSTIC_MANIFEST'])['acting_observer_profile_mode']
    require(mode in ('control', 'journal'), 'Exact fresh paired source mode')
    changes = 0
    if mode == 'journal':
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == 'native_current_head_capture_v1':
                node.module = 'grpo31_ACTING_action_journal_writer_resume_20261009'; changes += 1
        require(changes == 1, 'One original BASE installer route')
    return ast.fix_missing_locations(tree), path, {**routes, 'action_journal_BASE_install_import':changes}
