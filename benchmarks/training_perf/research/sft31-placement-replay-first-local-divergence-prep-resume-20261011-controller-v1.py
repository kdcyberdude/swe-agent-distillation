"""Default-off original one-Adam controller; only targeted export postcheck changes."""
import ast
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREFIX = 'sft31-placement-replay-first-local-divergence-prep-resume-20261011-'
_provider = HERE/'sft31-placement-replay-numerical-endpoint-recovery-resume-20261011-controller-v1.py'
_raw = _provider.read_bytes()
if hashlib.sha256(_raw).hexdigest() != 'cd63a3573a45dee96d22572dd16a900e5e0c96090e9a7efda3f66d5ac2b4224c':
    raise ValueError('Exact successful numerical endpoint controller')
_scope = {'__name__': 'first_local_controller_source', '__file__': str(_provider)}
exec(compile(_raw, str(_provider), 'exec'), _scope)
_original = _scope['_alias_source']
_old_verifier = ast.get_source_segment(_original, next(n for n in ast.parse(_original).body
    if isinstance(n, ast.FunctionDef) and n.name == 'verify_captures'))
_new_verifier = '''def verify_captures(active, plan, arm, base):
    observer = load(HERE/(PREFIX+'observer-v1.py'), 'exact_first_local_postcheck')
    observer.verify(active, plan, arm, base.worker)
'''
_changes = (
    ('sft31-placement-replay-numerical-endpoint-recovery-resume-20261011-', PREFIX),
    (_old_verifier, _new_verifier),
    ("all((active/f'rank{i}.pre-reduction.json').exists() and (active/f'rank{i}.pre-reduction.safetensors').exists() for i in range(6))",
     "all((active/f'rank{i}.first-local.json').exists() for i in range(6))"),
    ('NUMERICAL_LOCAL_GRADIENT_CAPTURE_ADAM1_COMPLETED_ALL_QUALIFICATION_HELD',
     'FIRST_LOCAL_DIVERGENCE_CAPTURE_ADAM1_COMPLETED_ALL_QUALIFICATION_HELD'))
_source = _original
for _before, _after in _changes:
    if _source.count(_before) != 1 or _after in _source:
        raise ValueError('One exact targeted controller postcheck seam')
    _source = _source.replace(_before, _after, 1)
_inverse = _source
for _before, _after in reversed(_changes):
    _inverse = _inverse.replace(_after, _before, 1)
if _inverse != _original:
    raise ValueError('Whole controller inverse: original endpoint/selected packing/cache verifier preserved')
exec(compile(_source, __file__+':targeted_export_postcheck_inverse', 'exec'), globals())
