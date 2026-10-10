"""V4 names only; exact frozen V3 cache validator and complete predecessor registry."""
import ast
import hashlib
from pathlib import Path

_v4_path = Path(__file__).resolve().with_name('sft31-current-gate-up-base-cache-resume-20261010-controller-v3.py')
_v4_raw = _v4_path.read_bytes()
assert hashlib.sha256(_v4_raw).hexdigest() == '55fff4da1b8c4028d6010c79e8f8406316f6eb439f6bface35af93b78dc5c473'
_v4_original = _v4_raw.decode()
_v4_tail = ast.get_source_segment(_v4_original, ast.parse(_v4_original).body[-1])
_v4_definitions = _v4_original.replace(_v4_tail, '# Final V3 controller execution follows the two exact V4 binding substitutions.', 1)
assert _v4_definitions.replace('# Final V3 controller execution follows the two exact V4 binding substitutions.', _v4_tail, 1) == _v4_original
exec(compile(_v4_definitions, __file__ + ':whole_V3_controller_definitions_inverse', 'exec'), globals())
_v4_cache_tail = ast.get_source_segment(_v3_source, ast.parse(_v3_source).body[-1])
assert _v4_cache_tail == "exec(compile(_cache_source,__file__+':whole_Ready_V4_cache_controller_inverse','exec'),globals())"
_v4_cache_definitions = _v3_source.replace(_v4_cache_tail, '# Final rendered controller execution follows the V4 binding.', 1)
assert _v4_cache_definitions.replace('# Final rendered controller execution follows the V4 binding.', _v4_cache_tail, 1) == _v3_source
exec(compile(_v4_cache_definitions, __file__ + ':whole_V3_render_definitions_inverse', 'exec'), globals())
_v4_changes = (("worker = load(HERE / (PREFIX + 'worker-v3.py'),", "worker = load(HERE / (PREFIX + 'worker-v4.py'),"),
               ("(worker.CB + 'worker-v1.py', PREFIX + 'worker-v3.py')", "(worker.CB + 'worker-v1.py', PREFIX + 'worker-v4.py')"))
_v4_controller_original = _cache_source
for _before, _after in _v4_changes:
    assert _cache_source.count(_before) == 1 and _after not in _cache_source
    _cache_source = _cache_source.replace(_before, _after)
_v4_inverse = _cache_source
for _before, _after in reversed(_v4_changes):
    _v4_inverse = _v4_inverse.replace(_after, _before)
assert _v4_inverse == _v4_controller_original, 'Whole V3 controller binding inverse'
exec(compile(_cache_source, __file__ + ':whole_V3_controller_binding_inverse', 'exec'), globals())
