"""Original seven-FD worker ingress; one native sparse-stage diagnosis."""
import importlib.util
from pathlib import Path
from types import FunctionType

HERE=Path(__file__).resolve().parent
PREFIX='baseline32k-large-attention-sparse-stage-'


def load(name,filename):
    spec=importlib.util.spec_from_file_location(name,HERE/filename)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


old=load('stage_original_integration_worker','baseline32k-large-attention-fused-op-integration-worker-v1.py')
operation=load('stage_native_operation',PREFIX+'operation-v1.py')
ROOT,native,require,read,write,sha=old.ROOT,old.native,old.require,old.read,old.write,old.sha
ENTRY=Path(__file__).resolve();PREP=HERE/(PREFIX+'PREP-v1.json');AP=HERE/(PREFIX+'admitted-v1.json')
EXECUTION=dict(old.EXECUTION,worker_seconds=30,controller_seconds=40,queue_seconds=45)
scope=dict(old.scope,operation=operation,EXECUTION=EXECUTION,ENTRY=ENTRY,PREP=PREP,AP=AP,__file__=__file__)
code=old.validate_plan.__code__
require(code.co_consts.count(120)==1,'One original queue timeout constant')
original_validate=FunctionType(code.replace(co_consts=tuple(45 if v==120 else v for v in code.co_consts)),scope,'original_validate')


def validate_plan(prep,plan):
    original_validate(prep,plan)
    require(plan['native_sparse_stage_capture']==operation.CAPTURE and
        plan['stage_scope']=='native_sparse_stage_diagnostic' and
        plan['job_label']=='baseline32k-large-attention-sparse-stage1924-AD102-v1',
        'One fixed unchanged native stage diagnosis, not a numerical/performance pass')
    return plan


scope['validate_plan']=validate_plan
for name in ('admission','queue_sources','identity_gate'):
    fn=getattr(old,name)
    bound=FunctionType(fn.__code__,scope,name,fn.__defaults__,fn.__closure__)
    scope[name]=bound;globals()[name]=bound
edits=old.edits+[
    ('        data=read_operand(row[\'tensors\'][\'reference\'],plan);reference=load(bytes(data));del data',
     '        reference={}  # Reference remains pinned; no oracle load/copy or rerun in this diagnostic.'),
    ('reference_tensors=reference,enabled=True)',
     "reference_tensors=reference,capture_output=output/'native-stages',enabled=True)"),
    ("        receipt.update(passed=True,completed_cases=results,diagnostic_screen_pass=all(\n            r['status'] in ('provisional_operation_screen_pass','stop_clearly_slower') for r in results),",
     "        receipt.update(passed=True,completed_cases=results,diagnostic_screen_pass=False,\n            native_sparse_stage_capture_complete=all(r['status']=='native_sparse_stage_capture_complete' for r in results),"),
]
run=old.operation.numeric.private(old.old.run,edits,scope);scope['run']=run
main=FunctionType(old.main.__code__,scope,'main',old.main.__defaults__)
stable_stat,read_operand=old.stable_stat,old.read_operand
if __name__=='__main__':main()
