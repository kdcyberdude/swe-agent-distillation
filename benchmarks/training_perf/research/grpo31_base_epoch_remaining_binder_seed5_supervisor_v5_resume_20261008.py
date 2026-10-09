"""Append-only seed5 launch identity retry; original owner checks and bounds."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import time
from types import FunctionType

import grpo31_base_epoch_next_supervisor_v4_resume_20261008 as prior

PRIOR_SHA = '164e241e4a1ef28b05872386b7640f6b3336a97573ab1a7d7e2c7493213559dd'
if hashlib.sha256(Path(prior.__file__).read_bytes()).hexdigest() != PRIOR_SHA:
    raise ValueError('Frozen fully qualified original supervisor changed')


def known_launch_identity(p, unit, allowed, *, invocation, deadline, audit_path):
    """Wait for only the known launch to reach an original allowed command."""
    started = time.monotonic(); attempts = []; owner = None; failure = None; last_ambiguity = None
    try:
        while True:
            if time.monotonic() >= deadline:
                if last_ambiguity is not None: raise last_ambiguity
                raise TimeoutError('Original known-launch identity boundary elapsed')
            ops = p.Ops(); original_run = ops.run
            def bounded_run(command, *, timeout):
                remaining = deadline - time.monotonic()
                if remaining <= 0: raise TimeoutError('Original known-launch identity boundary elapsed')
                return original_run(command, timeout=min(timeout, remaining))
            ops.run = bounded_run
            try:
                candidate = p.identity(ops, unit, allowed, invocation=invocation)
                if time.monotonic() > deadline:
                    raise TimeoutError('Original known-launch identity boundary elapsed')
                owner = candidate
                return owner
            except RuntimeError as error:
                if str(error) != 'QAT unit identity ambiguous: ' + unit:
                    raise
                last_ambiguity = error
                attempts.append({'type': type(error).__name__, 'message': str(error), 'monotonic': time.monotonic()})
                if time.monotonic() >= deadline:
                    raise
                observed = ops.show(unit)
                if (observed.get('InvocationID') not in ('', invocation)
                    or observed.get('ActiveState') not in ('active', 'activating')):
                    raise
                time.sleep(min(.05, max(0, deadline - time.monotonic())))
    except BaseException as error:
        failure = {'type': type(error).__name__, 'message': str(error)}
        raise
    finally:
        receipt = {'schema': 'grpo31_exact_returned_invocation_launch_identity_capture_v1',
            'unit': unit, 'returned_invocation': invocation, 'original_allowed_cmdlines': allowed,
            'deadline_monotonic': deadline, 'started_monotonic': started, 'finished_monotonic': time.monotonic(),
            'original_p_identity_unchanged': True, 'owner': owner, 'first_original_ambiguity': attempts[0] if attempts else None,
            'identity_ambiguity_count': len(attempts), 'retained_ambiguities': attempts[:32], 'failure': failure,
            'signals': 0, 'foreign_invocation_admitted': False}
        with Path(audit_path).open('x') as stream: stream.write(json.dumps(receipt, indent=2, allow_nan=False) + '\n')


def tree():
    value = copy.deepcopy(prior.tree(5)[0]); seams = {'preparation': 0, 'admission': 0, 'identity': 0}
    prefix = prior.names(5)
    routes = {prefix + '-preparation-v4.json': prefix + '-preparation-v5.json',
        prefix + '-admitted-plan-v5.json': prefix + '-admitted-plan-v6.json'}
    for node in ast.walk(value):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in routes:
            seams['preparation' if node.value.endswith('preparation-v4.json') else 'admission'] += 1
            node.value = routes[node.value]
        if isinstance(node, ast.Call) and ast.unparse(node) == "p.identity(p.Ops(), manifest['unit'], allowed, invocation=invocation)":
            node.func = ast.Name(id='known_launch_identity', ctx=ast.Load()); node.args[0] = ast.Name(id='p', ctx=ast.Load())
            node.keywords.extend([ast.keyword(arg='deadline', value=ast.parse('min(launches[name] + LAUNCH_MAX, began + PRELAUNCH_MAX)', mode='eval').body),
                ast.keyword(arg='audit_path', value=ast.parse("out / 'owner-identity-capture-v1.json'", mode='eval').body)])
            seams['identity'] += 1
    if set(seams.values()) != {1}: raise ValueError('Exactly two routes and one initial launch identity seam required')
    return ast.fix_missing_locations(value), seams, routes


def prepared(index):
    if index == 2: return prior.prepared(2)
    if index != 5: raise ValueError('Only next original seed5 and unchanged capacity namespace')
    namespace = prior.prepared(5)
    namespace.update(__name__='_grpo31_original_seed5_known_launch_identity', __file__=str(Path(__file__).resolve()),
        known_launch_identity=known_launch_identity)
    exec(compile(tree()[0], __file__, 'exec'), namespace)
    return namespace


def main():
    namespace = {**prior.main.__globals__, 'prepared': prepared, '__file__': __file__}
    function = FunctionType(prior.main.__code__, namespace, prior.main.__name__, prior.main.__defaults__, prior.main.__closure__)
    function.__kwdefaults__ = prior.main.__kwdefaults__
    return function()


if __name__ == '__main__': main()
