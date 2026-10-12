"""Receipt-only retry of unchanged FA2 arithmetic and retained-input ingress."""
from pathlib import Path
from types import FunctionType
previous = __import__('baseline32k-small-sft-fa2-local32k-worker-v1')
HERE, ROOT, native, operation, observer = (
    getattr(previous, name) for name in ('HERE', 'ROOT', 'native', 'operation', 'observer'))
require, read, write, sha, stable_stat, restore = (
    getattr(previous, name) for name in ('require', 'read', 'write', 'sha', 'stable_stat', 'restore'))
PREFIX, EXECUTION = previous.PREFIX, previous.EXECUTION
ENTRY = Path(__file__).resolve()
PREP = HERE/(PREFIX+'PREP-v2.json')
AP = HERE/(PREFIX+'admitted-v2.json')
validate_plan = previous.validate_plan
scope = dict(previous.scope, AP=AP, PREP=PREP, ENTRY=ENTRY,
             __file__=__file__, __doc__=__doc__)
for name in ('admission', 'queue_sources', 'identity_gate'):
    function = getattr(previous, name)
    scope[name] = FunctionType(function.__code__, dict(function.__globals__, **scope),
                              name, function.__defaults__, function.__closure__)
    globals()[name] = scope[name]
run = FunctionType(previous.run.__code__, dict(previous.run.__globals__, **scope), 'run')
scope['run'] = run
main = FunctionType(previous.main.__code__, dict(previous.main.__globals__, **scope), 'main')
if __name__ == '__main__':
    main()
