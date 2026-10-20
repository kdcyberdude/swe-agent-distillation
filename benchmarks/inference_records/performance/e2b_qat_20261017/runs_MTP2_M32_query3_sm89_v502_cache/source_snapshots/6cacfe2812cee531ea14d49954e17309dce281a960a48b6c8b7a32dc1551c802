"""Operation-only M32/four-warp host tile for native global three-query groups."""
import ast
import copy
import inspect
from pathlib import Path

import inference_adk_qat_prefill_reuse as prefill


def transform(source):
    original=prefill.transform(source)
    derived=copy.deepcopy(original)
    old=ast.parse('max_seqlen_q >= 64 and head_size == 512 and window_size == (-1, -1)',mode='eval').body
    new=ast.parse('max_seqlen_q == 3 and head_size == 512 and window_size == (-1, -1)',mode='eval').body
    guards=[n for n in ast.walk(derived) if isinstance(n,ast.IfExp)
        and ast.dump(n.test,include_attributes=False)==ast.dump(old,include_attributes=False)]
    if len(guards)!=2:
        raise ValueError('Require exactly the qualified tile and warp guards')
    for node in guards:
        node.test=copy.deepcopy(new)
    candidate=copy.deepcopy(ast.fix_missing_locations(derived))
    for node in guards:
        node.test=copy.deepcopy(old)
    if ast.dump(derived,include_attributes=False)!=ast.dump(original,include_attributes=False):
        raise ValueError('Undeclared host or arithmetic change')
    return candidate


def build(native):
    source=Path(inspect.getsourcefile(native)).read_text()
    namespace=dict(native.__globals__)
    exec(compile(transform(prefill.host_source(source)),'<query3-M32-host>','exec'),namespace)
    return namespace[native.__name__]


def cpu_controls(path):
    source=path.read_text()
    compile(transform(prefill.host_source(source)),'<query3-M32-CPU>','exec')
    try:
        prefill.host_source(source+'\n# changed source\n')
    except ValueError:
        pass
    else:
        raise ValueError('Unpinned native source accepted')
    return dict(passed=True,query_count=3,query_tile=32,num_warps=4,
        original_prefill_transform_restored=True,kernel_bodies_unchanged=True,
        source_drift_rejected=True,GPU_initialized=False)
