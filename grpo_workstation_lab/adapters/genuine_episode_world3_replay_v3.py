"""Exclude only the explicitly verified baseline backlink from old receipt coverage."""

import argparse
from pathlib import Path
from types import FunctionType

import genuine_episode_world3_replay_v2 as previous

ROOT, LAB = previous.ROOT, previous.LAB
require, digest = previous.require, previous.digest
read_json, pinned, linked_json = previous.read_json, previous.pinned, previous.linked_json


def complete_episode(spec, capture_parent, pins):
    if 'recovery_snapshot' not in spec:
        return previous.complete_episode(spec, capture_parent, pins)
    _, snapshot = linked_json(spec['recovery_snapshot'], pins)
    expected_baseline = snapshot['immutable_baseline']

    def receipt_links(joined):
        backlink = joined.get('immutable_recovery_baseline')
        require(backlink == expected_baseline, 'join immutable baseline backlink differs from root snapshot')
        linked_json(backlink, pins)
        # This backlink is created after the old baseline was frozen. All other
        # links retain the original coverage requirement, including nested ones.
        return previous.joined_links({key: value for key, value in joined.items()
                                      if key != 'immutable_recovery_baseline'})

    return FunctionType(previous.complete_episode.__code__,
        {**previous.__dict__, 'joined_links': receipt_links})(spec, capture_parent, pins)


_scope = {**previous.previous.__dict__, 'complete_episode': complete_episode, '__file__': __file__}
_preflight = FunctionType(previous.previous.preflight.__code__, _scope)


def preflight(path):
    manifest = read_json(path)
    for module in (previous, previous.previous):
        pinned(module.__file__, manifest['source_sha256'])
    return _preflight(path)


run = FunctionType(previous.previous.run.__code__, {**previous.previous.__dict__, 'preflight': preflight})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    arguments = parser.parse_args()
    run(arguments.manifest)
