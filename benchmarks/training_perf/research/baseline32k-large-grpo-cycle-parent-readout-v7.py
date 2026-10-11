"""Original CURRENT reader for the actual pending TRAIN8 epoch2 seed5 parent.

Only epoch, append-only names and actual parent receipt routes change.
"""
import ast
import copy
import inspect
from types import FunctionType

prior = __import__('baseline32k-large-grpo-cycle-parent-readout-v4')
base = prior.prior
HERE, ROOT = base.HERE, base.ROOT
PARENT = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-large-grpo-TRAIN8-collection-v8'
require, read, sha, pinned = base.require, base.read, base.sha, base.pinned


def routed(function, replacements, namespace):
    tree = ast.parse(inspect.getsource(function)); baseline = copy.deepcopy(tree)
    changes = []
    for node in ast.walk(tree):
        text = ast.unparse(node)
        if text in replacements:
            replacement = ast.parse(replacements[text], mode='eval').body
            changes.append((node, copy.deepcopy(node)))
            node.__class__ = replacement.__class__
            node.__dict__.clear(); node.__dict__.update(replacement.__dict__)
    require(len(changes) == len(replacements), 'Exact original epoch/metadata routes')
    rewritten = copy.deepcopy(tree)
    for node, original in changes:
        node.__class__ = original.__class__
        node.__dict__.clear(); node.__dict__.update(original.__dict__)
    require(ast.dump(tree) == ast.dump(baseline), 'Original function inverse exact outside epoch/metadata')
    exec(compile(ast.fix_missing_locations(rewritten), __file__ + ':' + function.__name__, 'exec'), namespace)
    return namespace[function.__name__]


archive_gate = routed(base.archive_gate, {
    'original.supervisor.names(0)': 'original.supervisor.names(2)',
    "'-preparation-v5.json'": "'-preparation-v8.json'",
}, dict(base.archive_gate.__globals__, PARENT=PARENT))


def prepared(epoch):
    require(epoch == 2, 'Only actual prescribed TRAIN8 parent epoch2')
    namespace = base.original.prepared(epoch)
    namespace.update(JOB=PARENT / 'worker/collection-phase', archive_gate=archive_gate,
        GPU_PLAN=HERE / (base.original.supervisor.names(epoch) + '-admitted-plan-v8.json'),
        GPU_PREP=HERE / (base.original.supervisor.names(epoch) + '-preparation-v8.json'),
        MANIFEST_PREP=HERE / (base.original.supervisor.names(epoch) + '-manifest-preparation-v8.json'))
    return namespace


body = base.audit_source
audit_source = FunctionType(body.__code__, dict(body.__globals__, PARENT=PARENT),
    body.__name__, body.__defaults__, body.__closure__)
audit = audit_source()

admitted_path = routed(base.admitted_path, {
    "'-admitted-v3.json'": "'-admitted-v7.json'",
}, dict(base.admitted_path.__globals__))
admission = routed(base.admission, {
    'epoch == 0': 'epoch == 2',
    "'-PREP-v3.json'": "'-PREP-v7.json'",
}, dict(base.admission.__globals__, admitted_path=admitted_path))


def export_chunk(spec, namespace):
    namespace['_actual_parent_JOB'] = PARENT
    return prior._export(spec, namespace)


if __name__ == '__main__':
    body = base.original.prior.prior.main
    namespace = dict(body.__globals__, prepared=prepared, admission=admission,
        audit=audit, export_chunk=export_chunk)
    main = FunctionType(body.__code__, namespace, body.__name__, body.__defaults__, body.__closure__)
    main.__kwdefaults__ = body.__kwdefaults__
    main()
