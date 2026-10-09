"""Strict TRAIN29 reader retaining the exact root packet source overlay."""
from pathlib import Path
import types

import e2b_next_TRAIN29_readout_resume_20261009_v1 as original
import e2b_next_TRAIN29_source_overlay_admission_resume_20261009_v1 as admission
from e2b_next_TRAIN29_group_resume_20261009_v1 import require, sha

ORIGINAL_SHA = '20339a6b42e6cd09d1ea228384a86573a197474aa5bd32c32f3e25e83852a736'


def prepared():
    require(sha(original.__file__) == ORIGINAL_SHA, 'Original strict TRAIN29 reader changed')
    basis = original.prepared()
    scope = {**basis.assess.__globals__, '__file__': str(Path(__file__).resolve()),
        'admitted': admission.admitted}
    # Keep the original semantic assessment and execution code byte for byte.
    for name in ('assess', 'main'):
        function = getattr(basis, name)
        scope[name] = types.FunctionType(function.__code__, scope, function.__name__,
            function.__defaults__, function.__closure__)
        scope[name].__kwdefaults__ = function.__kwdefaults__
    return types.SimpleNamespace(**scope)


if __name__ == '__main__':
    prepared().main()
