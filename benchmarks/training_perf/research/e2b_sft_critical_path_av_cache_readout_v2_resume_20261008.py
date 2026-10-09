"""CPU-only readout facade for the installed Torch bare UUID representation."""
import hashlib
import inspect
from pathlib import Path

import e2b_sft_critical_path_av_cache_readout_resume_20261008 as original

ORIGINAL_SHA = '5ce2219e1ed2b1b717064730aaa4a50cf6af0c1069ad5fa9424dff90a73778a0'
BEFORE = "v['UUID']==plan['uuids'][rank]"
AFTER = "'GPU-'+v['UUID']==plan['uuids'][rank]"


def prepared():
    path = Path(original.__file__)
    original.require(hashlib.sha256(path.read_bytes()).hexdigest() == ORIGINAL_SHA,
                     'Original prospective AV reader changed')
    source = inspect.getsource(original.cache_witnesses)
    original.require(source.count(BEFORE) == 1 and AFTER not in source,
                     'Exact installed UUID representation seam required')
    modified = source.replace(BEFORE, AFTER, 1)
    original.require(modified.replace(AFTER, BEFORE, 1) == source,
                     'All source/cache/resource/state checks must remain unchanged')
    namespace = dict(vars(original))
    exec(compile(modified, str(path) + ':bare_Torch_UUID', 'exec'), namespace)
    original.cache_witnesses = namespace['cache_witnesses']
    original.PREP = original.HERE / 'e2b-sft-critical-path-av-cache-readout-resume-20261008-preparation-v2.json'
    original.ADMITTED = original.HERE / 'e2b-sft-critical-path-av-cache-readout-resume-20261008-admitted-plan-v3.json'
    original.__file__ = str(Path(__file__).resolve())
    return original


if __name__ == '__main__':
    prepared().main()
