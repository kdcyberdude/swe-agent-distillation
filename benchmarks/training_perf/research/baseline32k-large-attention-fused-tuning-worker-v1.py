"""Default-off original retained-fixture worker with launch-only operation."""
import importlib.util
from pathlib import Path
from types import FunctionType

HERE = Path(__file__).resolve().parent
PREFIX = 'baseline32k-large-attention-fused-tuning-'
def load(name, filename):
    spec = importlib.util.spec_from_file_location(name, HERE/filename)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module); return module
old = load('tuning_original_worker2', 'baseline32k-large-attention-fused-op-numerical-worker-v2.py')
operation = load('tuning_launch_operation', PREFIX+'operation-v1.py')
ROOT, native, require, read, write, sha = old.ROOT, old.native, old.require, old.read, old.write, old.sha
ENTRY = Path(__file__).resolve(); PREP = HERE/(PREFIX+'PREP-v1.json'); AP = HERE/(PREFIX+'admitted-v1.json')
EXECUTION = dict(old.EXECUTION, worker_seconds=70, controller_seconds=80, queue_seconds=90)
scope = dict(old.scope, ROLES=old.ROLES, operation=operation, EXECUTION=EXECUTION, ENTRY=ENTRY, PREP=PREP, AP=AP, __file__=__file__)
original_code = old.old.validate_plan.__code__
require(original_code.co_consts.count(120) == 1, 'One original queue timeout constant')
original_validate = FunctionType(original_code.replace(co_consts=tuple(90 if v == 120 else v for v in original_code.co_consts)), scope, 'original_validate')
scope['original_validate'] = original_validate
masked_validate = FunctionType(old.validate_plan.__code__, scope, 'masked_validate')


def validate_plan(prep, plan):
    masked_validate(prep, plan)
    require(plan['launch_geometries'] == [list(x) for x in operation.GEOMETRIES]
        and plan['unchanged_kernel_source_sha256'] == operation.KERNEL_SHA,
        'Fixed control/two launch variants and original kernel arithmetic')
    return plan


scope.update(validate_plan=validate_plan, classify_case=old.classify_case)
for name in ('admission', 'queue_sources', 'identity_gate', 'run', 'main'):
    function = getattr(old, name)
    bound = FunctionType(function.__code__, scope, name, function.__defaults__, function.__closure__)
    scope[name] = bound; globals()[name] = bound
validate_record, stable_stat, read_operand = old.validate_record, old.stable_stat, old.read_operand
if __name__ == '__main__': main()
