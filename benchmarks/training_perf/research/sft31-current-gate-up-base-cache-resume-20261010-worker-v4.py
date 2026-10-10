"""Default-off V4; exact V3 private entry repair and complete archived predecessors."""
import hashlib
from pathlib import Path

_v4_path = Path(__file__).resolve().with_name('sft31-current-gate-up-base-cache-resume-20261010-worker-v3.py')
_v4_raw = _v4_path.read_bytes()
assert hashlib.sha256(_v4_raw).hexdigest() == '8d996846491fb6b9a5fa3d5df326a23c9317aba65b65636d0c508ff52e3d4aca'
_v4_original = _v4_raw.decode()
_v4_source = _v4_original
_v4_changes = (("prepare-{mode}-v3.json", "prepare-{mode}-v4.json"),
               ("admitted-{mode}-v3.json", "admitted-{mode}-v4.json"),
               ('controller-v3.py', 'controller-v4.py'))
for _before, _after in _v4_changes:
    assert _v4_source.count(_before) == 1 and _after not in _v4_source
    _v4_source = _v4_source.replace(_before, _after)
_v4_inverse = _v4_source
for _before, _after in reversed(_v4_changes):
    _v4_inverse = _v4_inverse.replace(_after, _before)
assert _v4_inverse == _v4_original, 'Whole frozen V3 worker inverse; names only'
exec(compile(_v4_source, __file__ + ':whole_V3_worker_name_inverse', 'exec'), globals())
