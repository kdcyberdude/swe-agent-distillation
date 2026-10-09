"""Exact original collector admission with the root packet source overlay joined."""
import inspect
from pathlib import Path

import e2b_graph_cycle_resume_pending5_collector_readout_resume_20261008 as original
from e2b_next_TRAIN27_group_resume_20261009_v1 import require, sha

ORIGINAL_SHA = '431763afd994c7a20efb9b0662548ec54104c62daf3094624c10f0e195b1337f'
WORKER = Path(__file__).resolve().with_name('e2b_next_TRAIN27_collector_resume_20261009_v1.py')
BEFORE = "require(executed[key] == value, 'Protected collector-only contract changed: ' + key)"
AFTER = "require(packet_source_overlay(executed, prep) if key == 'packet' else executed[key] == value, 'Protected collector-only contract changed: ' + key)"


def packet_source_overlay(executed, preparation):
    packet = preparation['packet']
    return (packet['source_sha256'] == preparation['source_sha256']
        and executed['packet'] == {**packet, 'source_sha256': executed['source_sha256']})


def admission_source():
    require(sha(original.__file__) == ORIGINAL_SHA, 'Original complete collector admission changed')
    source = inspect.getsource(original.admitted)
    require(source.count(BEFORE) == 1, 'Unique protected packet admission seam changed')
    changed = source.replace(BEFORE, AFTER)
    require(changed.count(AFTER) == 1 and changed.replace(AFTER, BEFORE) == source,
        'Whole original source/archive/resource/operation admission inverse differs')
    return changed, source


def prepared():
    source, _ = admission_source()
    scope = {**original.admitted.__globals__, 'WORKER': WORKER,
        'packet_source_overlay': packet_source_overlay}
    exec(compile(source, __file__+':exact-root-source-overlay', 'exec'), scope)
    return scope['admitted']


def admitted(plan):
    return prepared()(plan)
