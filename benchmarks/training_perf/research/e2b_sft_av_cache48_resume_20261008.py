"""Extend the exact six-update AV cache screen to the original 48-update fixture."""
import hashlib
import inspect
from pathlib import Path

import e2b_sft_critical_path_av_cache_resume_20261008 as pilot
import e2b_sft_critical_path_av_cache_config_resume_20261008 as cache

PILOT_SHA = '8615a4d31f5c4da7d97b1df8a1a09a10d24ff80fbe9fa29d7d9de945e796b5a2'
CACHE_SHA = 'c08302b67ebaf43e9f78ec6141bc9a0e312e8ed76cad14b4ca2a5613820d8050'
PATCHES = (
    ('e2b-sft-critical-path-av-cache-resume-20261008',
     'e2b-sft-av-cache48-resume-20261008', 2),
    ('from e2b_sft_critical_path_av_cache_config_resume_20261008 import configure as cached_configure',
     'from e2b_sft_av_cache48_resume_20261008 import configure as cached_configure', 1),
    ("index('--repeats')+1]=='6'", "index('--repeats')+1]=='48'", 1),
    ("counts['saved_calls']==counts['reused_calls']==245",
     "counts['saved_calls']==counts['reused_calls']==1715", 1),
)


def fork_source(source):
    changed = cache.fork_source(source)
    cache.require(changed.count('len(av_records) >= 245') == 1,
                  'Original seven-pass cache bound changed')
    changed = changed.replace('len(av_records) >= 245', 'len(av_records) >= 1715', 1)
    restored = changed.replace('len(av_records) >= 1715', 'len(av_records) >= 245', 1)
    cache.require(cache.inverse_source(restored) == source,
                  'Only the original 49-pass/35-layer cache count bound may change')
    return changed


def configure(text, mode, source_path, source_sha256):
    source = Path(source_path).read_text()
    cache.require(hashlib.sha256(source.encode()).hexdigest() == source_sha256
                  and mode == 'mlp_window_capacity', 'Original SAC source and selector required')
    namespace = dict(selected_av=cache.selected_av)
    exec(compile(fork_source(source), str(source_path) + ':49_pass_AV_cache', 'exec'), namespace)
    contexts, metadata = namespace['configure'](text, mode)
    cache.require(metadata['device_capacity_bytes'] > 28 * 2**30,
                  'AV cache remains restricted to the original 32GiB route')
    return contexts, metadata


def prepared():
    for module, digest in ((pilot, PILOT_SHA), (cache, CACHE_SHA)):
        cache.require(hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest() == digest,
                      'Frozen six-update source changed')
    original = inspect.getsource(pilot.main)
    changed = original
    for before, after, count in PATCHES:
        cache.require(changed.count(before) == count and after not in changed,
                      'Exact 48-update route/count seam changed')
        changed = changed.replace(before, after)
    restored = changed
    for before, after, count in reversed(PATCHES):
        cache.require(restored.count(after) == count, '48-update inverse seam changed')
        restored = restored.replace(after, before)
    cache.require(restored == original, '48-update entry changed beyond route/count metadata')
    namespace = {**vars(pilot), '__file__': str(Path(__file__).resolve()), 'fork_source': fork_source}
    exec(compile(changed, str(Path(__file__).resolve()) + ':original_AV_pilot_main', 'exec'), namespace)
    return namespace['main']


if __name__ == '__main__':
    prepared()()
