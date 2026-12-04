"""One CPU rebuild plus cadence/prefix/owner refresh regressions; no device calls."""
from pathlib import Path

source = Path(__file__).with_name('small_sft62_pm_deferred_cpu.py').read_text()
for before,after in [
    ('small_sft62_pm_deferred_build.py','small_sft62_pm100_build.py'),
    ('test_small_sft62_pm_deferred.py','test_small_sft62_pm100.py'),
    ('Sampling10ms, decode100ms, firstguard, allsampleIDs, everyoriginalbyte/timestamp/cap/ownercheck retained',
     'Sampling100ms, decode100ms, ten-second tail remains100 complete samples, allsampleIDs/originalbyte/timestamp/cap/ownerchecks retained; known own runner IDs refreshed after slow snapshot')]:
    if source.count(before) != 1: raise ValueError('Original CPU driver seam changed')
    source = source.replace(before,after,1)
exec(compile(source,__file__+':CPU','exec'),globals())
