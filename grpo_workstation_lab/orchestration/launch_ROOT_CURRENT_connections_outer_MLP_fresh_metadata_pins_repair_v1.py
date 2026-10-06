"""Add the earned dynamic metadata pins before original fresh construction."""
import argparse
import sys
from types import FunctionType
from pathlib import Path as _RepairPath
REPAIR_SOURCE = _RepairPath(__file__).resolve()
import launch_native_CURRENT_connections_outer_MLP_fresh_parent_v1 as _original_parent

globals().update({name: value for name, value in vars(_original_parent).items()
                  if not name.startswith('__')})
__file__ = _original_parent.__file__
for _name, _value in vars(_original_parent).items():
    if isinstance(_value, FunctionType) and _value.__globals__ is vars(_original_parent):
        _cloned = FunctionType(_value.__code__, globals(), _value.__name__,
                               _value.__defaults__, _value.__closure__)
        _cloned.__kwdefaults__ = _value.__kwdefaults__
        globals()[_name] = _cloned

REPAIR_REVIEW = G / 'reports/ROOT_CURRENT_connections_fresh_binding_root_cause_CPU_review_v2.json'
repair_review_link = None


def validate_manifest_without_writing(manifest):
    pins = manifest['source_sha256']
    evidence = eight.source_gate(current.checked(manifest['CURRENT_update_manifest']))
    for relative, digest in evidence['source_sha256'].items():
        c.require(relative not in pins or pins[relative] == digest,
                  'Static and earned dynamic source pins must agree')
        pins[relative] = digest
    pins[str(REPAIR_SOURCE.relative_to(R))] = p.sha(REPAIR_SOURCE)
    if repair_review_link:
        pins[str(REPAIR_REVIEW.relative_to(R))] = repair_review_link['sha256']
    manifest['source_sha256'] = dict(sorted(pins.items()))
    return _original_parent.validate_manifest_without_writing(manifest)


def repaired_main():
    global repair_review_link
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--repair-review-sha')
    args, remaining = parser.parse_known_args()
    c.require('--execute' not in remaining or args.repair_review_sha,
              'Explicit ROOT repair review required for execution')
    if args.repair_review_sha:
        repair_review_link = {'path': str(REPAIR_REVIEW), 'sha256': args.repair_review_sha}
        peer = current.checked(repair_review_link)
        c.require(peer['status'] == 'pass_CPU_source_scope_only'
                  and peer['independent_review'] is True
                  and peer['repair_source'] == {'path': str(REPAIR_SOURCE),
                                               'sha256': p.sha(REPAIR_SOURCE)},
                  'Exact independent metadata-only repair review required')
    sys.argv = [sys.argv[0], *remaining]
    main()


if __name__ == '__main__':
    repaired_main()
