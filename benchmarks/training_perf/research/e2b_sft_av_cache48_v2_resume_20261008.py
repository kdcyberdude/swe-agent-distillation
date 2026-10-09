"""Append-only routes for corrected 48-update metadata; cache arithmetic unchanged."""
import hashlib
import inspect
from pathlib import Path

import e2b_sft_av_cache48_resume_20261008 as prior

SOURCE = Path(prior.__file__).resolve()
SOURCE_SHA = 'a1b3fa324a457228c0afce13fd470293fdc669cb2082296f604c359f445a42a9'


def prepared():
    prior.cache.require(hashlib.sha256(SOURCE.read_bytes()).hexdigest() == SOURCE_SHA,
                        'Original qualified 48-update wrapper changed')
    original = prior.prepared()
    source = inspect.getsource(prior.pilot.main)
    for before, after, count in prior.PATCHES:
        prior.cache.require(source.count(before) == count, 'Original counted source seam')
        source = source.replace(before, after)
    routes = [('preparation-v1.json', 'preparation-v2.json'),
              ('admitted-plan-v2.json', 'admitted-plan-v3.json')]
    changed = source
    for before, after in routes:
        prior.cache.require(changed.count(before) == 1 and after not in changed,
                            'Exact metadata route seam')
        changed = changed.replace(before, after, 1)
    restored = changed
    for before, after in reversed(routes):
        restored = restored.replace(after, before, 1)
    prior.cache.require(restored == source, 'Only two metadata routes may change')
    namespace = {**original.__globals__, '__file__': str(Path(__file__).resolve())}
    exec(compile(changed, __file__ + ':exact-original-cache48-main', 'exec'), namespace)
    return namespace['main']


if __name__ == '__main__':
    prepared()()
