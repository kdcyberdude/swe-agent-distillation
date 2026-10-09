"""Append-only routes to exact identity-derived original service templates."""
import ast
import hashlib
from pathlib import Path
from types import FunctionType

import grpo31_base_epoch_next_supervisor_v3_resume_20261008 as prior

SOURCE=Path(prior.__file__).resolve()
SOURCE_SHA='e5bfe0fd2963bf3bafb6d076d3cc1a9b381fbc8fd48cbb1b93834101fa145856'
if hashlib.sha256(SOURCE.read_bytes()).hexdigest()!=SOURCE_SHA:raise ValueError('Frozen complete original supervisor namespace changed')
resource=prior.resource
unresolved_globals=prior.unresolved_globals


def names(index):
    if type(index) is not int or index not in (2,3,4,5):raise ValueError('Exactly original namespace indices2..5 required')
    return prior.prior.prior.names(index)


def tree(index):
    prefix=names(index);tree,_,_=prior.tree(index)
    routes={prefix+'-preparation-v3.json':prefix+'-preparation-v4.json',prefix+'-admitted-plan-v4.json':prefix+'-admitted-plan-v5.json'}
    seams={key:0 for key in routes}
    for node in ast.walk(tree):
        if isinstance(node,ast.Constant) and isinstance(node.value,str) and node.value in routes:
            seams[node.value]+=1;node.value=routes[node.value]
    if set(seams.values())!={1}:raise ValueError('Exact original next-template routes changed')
    return ast.fix_missing_locations(tree),seams,routes


def prepared(index):
    source_tree,_,_=tree(index)
    namespace={'__name__':'_grpo31_original_exact_template_next_attempt','__file__':str(Path(__file__).resolve()),
        'resource':resource,'partial_gate':prior.prior.prior.partial_gate,'inspection_safe_drain':prior.prior.prior.prior.inspection_safe_drain}
    exec(compile(source_tree,__file__,'exec'),namespace)
    for scope in (namespace,vars(namespace['service']),vars(namespace['d'])):
        if unresolved_globals(scope)['missing']:raise ValueError('Unresolved original execute namespace')
    return namespace


def main():
    namespace={**prior.main.__globals__,'prepared':prepared,'__file__':__file__}
    function=FunctionType(prior.main.__code__,namespace,prior.main.__name__,prior.main.__defaults__,prior.main.__closure__)
    function.__kwdefaults__=prior.main.__kwdefaults__
    return function()


if __name__=='__main__':main()
