"""Strict TRAIN28 reader retaining the exact root packet source overlay."""
from pathlib import Path
import types

import e2b_next_TRAIN28_readout_resume_20261009_v1 as original
import e2b_next_TRAIN28_source_overlay_admission_resume_20261009_v1 as admission
from e2b_next_TRAIN28_group_resume_20261009_v1 import require, sha

ORIGINAL_SHA = 'b2e549f433d6d0915fa44a659b0b0e5920fd2e5a9e15c4bf6bf4c34e99286e8f'


def prepared():
    require(sha(original.__file__) == ORIGINAL_SHA, 'Original strict TRAIN28 reader changed')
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
