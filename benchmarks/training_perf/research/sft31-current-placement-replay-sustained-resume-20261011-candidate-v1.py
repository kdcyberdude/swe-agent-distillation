"""Held cyclic placement marker; exact original-six cache/placement binding."""
import ast,hashlib,importlib.util
from pathlib import Path
from types import FunctionType
HERE=Path(__file__).resolve().parent
PRIOR=HERE/'sft31-current-placement-replay-combined-resume-20261011-candidate-v1.py'
if hashlib.sha256(PRIOR.read_bytes()).hexdigest()!='4ee0bf86771064f74d911e8eb923b937648873096362c0740ebe1f854fbe295c':raise ValueError('Exact combined candidate')
spec=importlib.util.spec_from_file_location('sustained_exact_combined_candidate',PRIOR)
prior=importlib.util.module_from_spec(spec);spec.loader.exec_module(prior)
placement,PLACE,require,binding_source=prior.placement,prior.PLACE,prior.require,prior.binding_source
raw=PRIOR.read_text();node=next(n for n in ast.parse(raw).body if isinstance(n,ast.FunctionDef) and n.name=='marker')
_original=ast.get_source_segment(raw,node)
CHANGES=(('0<=value[0]<=6','0<=value[0]<=512'),('Warm plus original Adam1..6 cache marker','Warm plus bounded genuine Adam1..N cache marker'),
    ('index==(0 if repetition==0 else repetition-1)','index==(0 if repetition==0 else (repetition-1)%6)'))
_source=_original
for before,after in CHANGES:
    require(_source.count(before)==1 and after not in _source,'One cyclic marker seam');_source=_source.replace(before,after,1)
_inverse=_source
for before,after in reversed(CHANGES):_inverse=_inverse.replace(after,before,1)
require(_inverse==_original,'Whole marker inverse; only bound and original cyclic index')
exec(compile(_source,__file__+':cyclic_marker_inverse','exec'),globals())
build_route=FunctionType(prior.build_route.__code__,globals(),'build_route')
if __name__=='__main__':print('{"default_off":true,"GPU_calls":0}')
