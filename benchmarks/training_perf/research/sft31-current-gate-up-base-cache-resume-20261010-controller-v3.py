"""Cache V3 controller; unchanged tensor/count/retirement validator."""
import hashlib
from pathlib import Path

_v3_here = Path(__file__).resolve().parent
_v3_prefix = 'sft31-current-gate-up-base-cache-resume-20261010-'
_v3_path = _v3_here / (_v3_prefix + 'controller-v2.py')
_v3_raw = _v3_path.read_bytes()
assert hashlib.sha256(_v3_raw).hexdigest() == '79966eb61464d514cf50bd3810ea1343b62d5420ee369c8688631450cfbe3881'
_v3_source = _v3_raw.decode().replace('worker-v2.py', 'worker-v3.py')
assert _v3_source.replace('worker-v3.py', 'worker-v2.py') == _v3_raw.decode()
exec(compile(_v3_source, __file__ + ':whole_V2_controller_name_inverse', 'exec'), globals())
