"""V2 identities only; frozen reverse Adam1 worker implementation retained."""
import sys
if __name__ == '__main__' and '--run' not in sys.argv:
    print('{"default_off":true,"GPU_calls":0}'); raise SystemExit
import hashlib
from pathlib import Path

_provider = Path(__file__).with_name('sft31-astra-reverse-prefetch-resume-20261011-worker-v1.py')
_raw = _provider.read_bytes()
if hashlib.sha256(_raw).hexdigest() != 'f3d7796c3bcc8e87051cb8e6d7437ea8e3448f9dc9d9907cbd4bb8b70042ffa1':
    raise ValueError('Frozen V1 scheduling implementation required')
_physical_name = __name__
try:
    __name__ = 'private_reverse_V2_identities'
    exec(compile(_raw, str(_provider) + ':frozen_V1', 'exec'), globals())
finally:
    __name__ = _physical_name
PREP = HERE / (PREFIX + 'preparation-v2.json')
APS = {'candidate': HERE / (PREFIX + 'admitted-candidate-v2.json')}
if __name__ == '__main__':
    main()
