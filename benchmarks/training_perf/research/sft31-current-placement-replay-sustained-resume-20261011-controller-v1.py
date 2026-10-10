"""Held actual-N cache and cyclic selected-policy accounting; no C0 exemption."""
import ast,hashlib,importlib.util
from pathlib import Path
from types import FunctionType
HERE=Path(__file__).resolve().parent
OLD='sft31-current-placement-replay-combined-resume-20261011-'
NEW='sft31-current-placement-replay-sustained-resume-20261011-'
path=HERE/(OLD+'controller-v1.py')
if hashlib.sha256(path.read_bytes()).hexdigest()!='348a89b3376bafe9779e0ebaa108ccb0d0fa40e98708266a57350629918503fa':raise ValueError('Exact closed original-six controller')
spec=importlib.util.spec_from_file_location('sustained_original_six_controller',path)
_prior=importlib.util.module_from_spec(spec);spec.loader.exec_module(_prior)
require=_prior.require
def definition(path,name):
    raw=path.read_text();node=next(n for n in ast.parse(raw).body if isinstance(n,ast.FunctionDef) and n.name==name)
    return ast.get_source_segment(raw,node)
def change(source,changes,label):
    rendered=_prior.worker.seams.change(source,changes);inverse=rendered
    for before,after in reversed(changes):inverse=inverse.replace(after,before,1)
    require(inverse==source,'Whole '+label+' inverse');return rendered
POLICY_SHA=_prior.POLICY_SHA
_length_original=definition(_prior.accounting,'selected_lengths')
_length_changes=(("len(report['rows'])==7","2<=len(report['rows'])<=513"),
    ('All42 warm/Adam1..6 rows retained','All six ranks retain warm plus actual-N rows'),
    ('index=0 if step==0 else step-1','index=0 if step==0 else (step-1)%6'),
    ('Original warm/reset/Adam order and global objective on42 rows','Original warm/reset/Adam order and global objective on cyclic rows'))
_length_source=change(_length_original,_length_changes,'selected-length cyclic lookup')
exec(compile(_length_source,__file__+':actual_selected_cyclic_lengths','exec'),globals())
_cache_original=definition(HERE/(_prior.worker.CAC+'controller-v2.py'),'verify_cache')
_cache_changes=(("n==6 and plan['expected_cache_counts']==worker.cache_counts(n)",
    "type(n) is int and 1<=n<=512 and plan['expected_cache_counts']==worker.cache_count_contract()"),
    ('Original-six cache endpoint','Exact bounded actual-N cache endpoint'))
_cache_source=change(_cache_original,_cache_changes,'cache endpoint')
exec(compile(_cache_source,__file__+':actual_N_cache_terminal_ledger','exec'),globals())
_original=_prior._source
CHANGES=(("PREFIX = '"+OLD+"'","PREFIX = '"+NEW+"'"),)
_source=change(_original,CHANGES,'joint controller identity')
_physical_name=__name__
try:
    __name__='private_sustained_controller_definitions_before_main'
    exec(compile(_source,__file__+':whole_joint_controller_cyclic_accounting','exec'),globals())
finally:__name__=_physical_name
policy=worker._placement.prior.load_policy()
if __name__=='__main__':
    node=next(n for n in ast.parse(_source).body if isinstance(n,ast.If) and ast.unparse(n.test)=="__name__ == '__main__'")
    exec(compile(ast.Module(body=[node],type_ignores=[]),__file__+':physical_main_after_sustained_controller_guards','exec'),globals())
