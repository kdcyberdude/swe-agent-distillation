"""Default-off V3: bind actual family entry in the private nested lease namespace."""
import ast
import hashlib
from pathlib import Path

_v3_here = Path(__file__).resolve().parent
_v3_prefix = 'sft31-current-gate-up-base-cache-resume-20261010-'
_v3_path = _v3_here / (_v3_prefix + 'worker-v2.py')
_v3_raw = _v3_path.read_bytes()
if hashlib.sha256(_v3_raw).hexdigest() != '47d104223ed51260ca131d851c5646fd21abc343649f97aa304fc6cac5236f68':
    raise ValueError('Frozen failed actual cache V2 worker')
_v3_original = _v3_raw.decode()
_v3_tail = ast.get_source_segment(_v3_original, ast.parse(_v3_original).body[-1])
assert _v3_tail == "exec(compile(_cache_source,__file__+':whole_Ready_V4_cache_learner_inverse','exec'),globals())"
_v3_definitions = _v3_original.replace(_v3_tail, '# Original late source execution follows after the V3 namespace repair.', 1)
assert _v3_definitions.replace('# Original late source execution follows after the V3 namespace repair.', _v3_tail, 1) == _v3_original
exec(compile(_v3_definitions, __file__ + ':whole_frozen_V2_definitions_inverse', 'exec'), globals())
_v3_build = next(node for node in ast.parse(_v3_original).body if isinstance(node, ast.FunctionDef) and node.name == '_cache_build_route')
_v3_build_source = ast.get_source_segment(_v3_original, _v3_build)
_v3_fixed_build = _ready.seams.change(_v3_build_source, (
    ('    route.namespace.update(admission=admission,AP=AP,PREP=PREP)',
     '    route.namespace.update(admission=admission,AP=AP,PREP=PREP,__file__=str(ENTRY))'),))
exec(compile(_v3_fixed_build, __file__ + ':private_actual_entry_namespace_inverse', 'exec'), globals())
_v3_source = _ready.seams.change(_cache_source, (
    ("f'prepare-{mode}-v2.json'", "f'prepare-{mode}-v3.json'"),
    ("f'admitted-{mode}-v2.json'", "f'admitted-{mode}-v3.json'"),
    ("PREFIX + 'controller-v2.py'", "PREFIX + 'controller-v3.py'")))
exec(compile(_v3_source, __file__ + ':whole_V2_learner_name_inverse', 'exec'), globals())
