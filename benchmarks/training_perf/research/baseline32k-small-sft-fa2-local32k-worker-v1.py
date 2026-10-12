"""Pinned original seven-FD ingress; bundled SM89 FlashAttention2 diagnostic."""
from pathlib import Path
import time
from types import FunctionType

prior = __import__('baseline32k-small-sft-window32k-diagnostic-worker-v2')
operation = __import__('baseline32k-small-sft-fa2-local32k-operation-v1')
observer = __import__('baseline32k-SFT600-observer-v1')
HERE, ROOT, native = prior.HERE, prior.ROOT, prior.native
require, read, write, sha, stable_stat, restore = (
    getattr(prior, name) for name in ('require', 'read', 'write', 'sha', 'stable_stat', 'restore'))
PREFIX = 'baseline32k-small-sft-fa2-local32k-'
ENTRY = Path(__file__).resolve()
PREP = HERE / (PREFIX + 'PREP-v1.json')
AP = HERE / (PREFIX + 'admitted-v1.json')
EXECUTION = dict(prior.EXECUTION, worker_seconds=100, controller_seconds=110,
                 queue_seconds=120, host_RAM_bytes=8*2**30)
validate_plan = observer.private(prior.validate_plan, None,
    [("plan['timeout_seconds']==90", "plan['timeout_seconds']==120", 1)],
    globals_override=dict(EXECUTION=EXECUTION, operation=operation))
dense_incoming_stride = prior.dense_incoming_stride
scope = dict(prior.scope, AP=AP, PREP=PREP, ENTRY=ENTRY, EXECUTION=EXECUTION,
             operation=operation, validate_plan=validate_plan, __file__=__file__, __doc__=__doc__)
for name in ('admission', 'queue_sources', 'identity_gate'):
    function = getattr(prior.old.old, name)
    scope[name] = FunctionType(function.__code__, scope, name,
                              function.__defaults__, function.__closure__)
    globals()[name] = scope[name]


def resolve_backend(deadline):
    return operation.configure(deadline, enabled=True)


after = prior.after.replace("output/'window32k.result.json'", "output/'fa2-local32k.result.json'").replace(
    "label='window32k'", "label='fa2-local32k'")
edits = [(before, after if before == prior.old.before else replacement, 1)
         for before, replacement in prior.edits]
edits += [
    ("signal.alarm(EXECUTION['worker_seconds'])",
     "worker_deadline=time.monotonic()+100;signal.alarm(EXECUTION['worker_seconds'])", 1),
    ('    torch.cuda.set_device(0)\n',
     '    torch.cuda.set_device(0)\n    operation=resolve_backend(worker_deadline)\n', 1),
]
run = observer.private(prior.old.old.run, None, edits,
    globals_override=dict(scope, time=time, resolve_backend=resolve_backend))
scope['run'] = run
main = FunctionType(prior.main.__code__, scope, 'main')
if __name__ == '__main__':
    main()
