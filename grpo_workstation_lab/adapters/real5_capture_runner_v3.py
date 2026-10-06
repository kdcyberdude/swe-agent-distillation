"""Bind the frozen exact-token manager to the combined competition 32k budget."""
import hashlib
from pathlib import Path
import sys

import real5_capture_runner_v2 as prior

CONTEXT_SOURCE = prior.prior.ROOT / 'benchmarks/resum_context.py'
CONTEXT_SHA = '397465121605210b0683fc3fcc111ce2d797be681383d5d61cef7d66e87b0c4a'


def install_competition_context():
    if hashlib.sha256(CONTEXT_SOURCE.read_bytes()).hexdigest() != CONTEXT_SHA:
        raise ValueError('frozen context manager source drift')
    sys.path.insert(0, str(CONTEXT_SOURCE.parent))
    import resum_context
    if Path(resum_context.__file__).resolve() != CONTEXT_SOURCE:
        raise ValueError('original context manager module differs')
    original = resum_context.ContextManager

    class Competition32kContextManager(original):
        def __init__(self, **kwargs):
            if kwargs.get('context') != 32768 or kwargs.get('lab_exact_ceiling') is not True:
                raise ValueError('combined 32768 exact-token context required')
            # The pinned constructor only initializes state; it makes no calls.
            # Keep the actual context at 32768 and activate all inherited exact
            # paths before the instance can escape this constructor.
            super().__init__(**{**kwargs, 'lab_exact_ceiling': False})
            self.lab_exact_ceiling = True
            self.safety_margin = 0

    resum_context.ContextManager = Competition32kContextManager
    return Competition32kContextManager


def main():
    install_competition_context()
    prior.main()


if __name__ == '__main__':
    main()
