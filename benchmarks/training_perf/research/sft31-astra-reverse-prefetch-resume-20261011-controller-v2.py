"""V2 worker/AP identities; native controller and early NUMEXPR setup retained."""
import sys
if __name__ == '__main__' and '--run' not in sys.argv:
    print('{"default_off":true,"GPU_calls":0}'); raise SystemExit
import hashlib
from pathlib import Path

_provider = Path(__file__).with_name('sft31-astra-reverse-prefetch-resume-20261011-controller-v1.py')
_raw = _provider.read_bytes()
if hashlib.sha256(_raw).hexdigest() != '7e8c575617b831a5aa14f055f6e45c2405dea7e9ae69d211ac6d89e3029de89e':
    raise ValueError('Frozen V1 N1/ordering controller required')
_physical_name = __name__
try:
    __name__ = 'private_reverse_V2_controller_identities'
    exec(compile(_raw, str(_provider) + ':frozen_V1', 'exec'), globals())
    _before = "PREFIX+'worker-v1.py'"
    _after = "PREFIX+'worker-v2.py'"
    if _source.count(_before) != 2:
        raise ValueError('Exactly two native worker selectors')
    _v2_source = _source.replace(_before, _after)
    if _v2_source.replace(_after, _before) != _source:
        raise ValueError('Whole controller worker-identity inverse')
    exec(compile(_v2_source, __file__ + ':V2_worker_identities', 'exec'), globals())
finally:
    __name__ = _physical_name
if __name__ == '__main__':
    main()
