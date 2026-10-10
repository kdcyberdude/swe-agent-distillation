"""Arm A controller: cache ledger plus exact selected-policy packing accounting."""
import ast,hashlib,importlib.util
from pathlib import Path
from types import FunctionType
HERE=Path(__file__).resolve().parent
OLD='sft31-current-gate-up-base-cache-resume-20261010-'
NEW='sft31-current-placement-replay-combined-resume-20261011-'
path=HERE/(OLD+'controller-v4.py')
if hashlib.sha256(path.read_bytes()).hexdigest()!='6993e3b3c45c4ea8340b1df3aa8ea092eadbcfda335e08212fbbb726d8775102':raise ValueError('Exact cache controller')
spec=importlib.util.spec_from_file_location('combined_exact_cache_controller',path)
_cache=importlib.util.module_from_spec(spec);spec.loader.exec_module(_cache)
accounting=HERE/'sft31-current-placement-postcheck-recovery-resume-20261011-validator-v1.py'
if hashlib.sha256(accounting.read_bytes()).hexdigest()!='572935dd5896a0aea1b4138ce07eb511618da2b8a72e84f18571c6eb55f05768':raise ValueError('Exact corrected selected-length accounting')
accounting_source=accounting.read_text()
node=next(n for n in ast.parse(accounting_source).body if isinstance(n,ast.FunctionDef) and n.name=='selected_lengths')
POLICY_SHA='c7313797267eca517798b518ad26474f53320757a3d7c935484d152a5fb01b31'
exec(compile(ast.Module(body=[node],type_ignores=[]),str(accounting)+':selected_lengths_only_no_failure_waiver','exec'),globals())
_original=_cache._cache_source
BEFORE="        lengths = [batches[0]['per_rank'][rank]['input_tokens']] + [batches[(step - 1) % 6]['per_rank'][rank]['input_tokens'] for step in range(1, n + 1)]"
AFTER='        lengths = selected_lengths(report, rank, plan, policy)'
CHANGES=(("PREFIX = '"+OLD+"'","PREFIX = '"+NEW+"'"),
    ("worker = load(HERE / (PREFIX + 'worker-v4.py'),","worker = load(HERE / (PREFIX + 'worker-v1.py'),"),
    ("(worker.CB + 'worker-v1.py', PREFIX + 'worker-v4.py')","(worker.CB + 'worker-v1.py', PREFIX + 'worker-v1.py')"),
    (BEFORE,AFTER))
_source=_cache.worker.seams.change(_original,CHANGES);_inverse=_source
for before,after in reversed(CHANGES):_inverse=_inverse.replace(after,before,1)
if _inverse!=_original:raise ValueError('Whole cache controller inverse; exact selected-length lookup only')
verify_cache=FunctionType(_cache.verify_cache.__code__,globals(),'verify_cache')
_physical_name=__name__
try:
    __name__='private_combined_controller_definitions'
    exec(compile(_source,__file__+':whole_cache_controller_selected_accounting_inverse','exec'),globals())
finally:__name__=_physical_name
policy=worker._placement.prior.load_policy()
if __name__=='__main__':
    node=next(n for n in ast.parse(_source).body if isinstance(n,ast.If) and ast.unparse(n.test)=="__name__ == '__main__'")
    exec(compile(ast.Module(body=[node],type_ignores=[]),__file__+':physical_controller_main_after_all_guards','exec'),globals())
