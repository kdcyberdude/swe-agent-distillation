"""Original earned fixture/finite/cleanup worker; bounded observer operation route."""
import importlib.util
from pathlib import Path
from types import FunctionType

HERE = Path(__file__).resolve().parent
PREFIX = 'baseline32k-event-completion-probe-'
def load(name, filename):
    spec = importlib.util.spec_from_file_location(name, HERE/filename)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module); return module
old = load('completion_original_worker2','baseline32k-large-attention-fused-op-numerical-worker-v2.py')
operation = load('completion_probe_operation',PREFIX+'operation-v1.py')
ROOT,native,require,read,write,sha = old.ROOT,old.native,old.require,old.read,old.write,old.sha
ENTRY = Path(__file__).resolve(); PREP = HERE/(PREFIX+'PREP-v1.json'); AP = HERE/(PREFIX+'admitted-v1.json')
EXECUTION = dict(old.EXECUTION,worker_seconds=30,controller_seconds=40,queue_seconds=45)
scope = dict(old.scope,ROLES=old.ROLES,operation=operation,EXECUTION=EXECUTION,ENTRY=ENTRY,PREP=PREP,AP=AP,__file__=__file__)
code = old.old.validate_plan.__code__
require(code.co_consts.count(120)==1,'One original timeout constant')
scope['original_validate'] = FunctionType(code.replace(co_consts=tuple(45 if v==120 else v for v in code.co_consts)),scope,'original_validate')
masked_validate = FunctionType(old.validate_plan.__code__,scope,'masked_validate')


def validate_plan(prep,plan):
    masked_validate(prep,plan)
    require(plan['observer_policy']==operation.OBSERVER_POLICY
        and plan['benchmark_families']==list(operation.FAMILIES), 'Fixed actual observer coverage/overhead gates')
    return plan


scope.update(validate_plan=validate_plan,classify_case=old.classify_case)
for name in ('admission','queue_sources','identity_gate','run','main'):
    fn = getattr(old,name)
    bound = FunctionType(fn.__code__,scope,name,fn.__defaults__,fn.__closure__)
    scope[name]=bound; globals()[name]=bound
validate_record,stable_stat,read_operand = old.validate_record,old.stable_stat,old.read_operand
if __name__=='__main__':main()
