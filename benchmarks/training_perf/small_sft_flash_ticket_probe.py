"""Reuse original represented-input gates for the bounded ticket diagnostic."""
import inspect
import json
from pathlib import Path

import small_sft_flash_coloring_probe as original
import small_sft_flash_coloring as provider


STATUSES = []


def checked(library, *operands):
    gradients = library.backward(*operands)
    assert len(gradients) == 4
    # Keep every status live, including timed calls. Validate after the bracket
    # without injecting a host synchronization into every timed backward.
    STATUSES.append(gradients[3])
    return gradients[:3]


def replace(source, before, after):
    assert source.count(before) == 1, before
    changed = source.replace(before, after)
    assert changed.replace(after, before) == source
    return changed


native_create = inspect.getsource(provider.create)
native_create = replace(native_create, "'small_sft_flash_coloring_ext'", "'small_sft_flash_ticket_ext'")
native_create = replace(native_create, '_colored_backward=library.backward',
                        '_colored_backward=lambda *operands:_checked(library, *operands)')
scope = {**vars(provider), '_checked':checked}
exec(compile(native_create, __file__+':native-forward-provider', 'exec'), scope)
provider.create = scope['create']

raw = inspect.getsource(original.raw_checks)
raw = replace(raw, "'small_sft_flash_coloring_ext'", "'small_sft_flash_ticket_ext'")
before = 'library.backward(*args[:6])'
assert raw.count(before) == 3
changed = raw.replace(before, '_checked(library, *args[:6])')
assert changed.replace('_checked(library, *args[:6])', before) == raw
scope = {**vars(original), '_checked':checked}
exec(compile(changed, __file__+':raw-ticket-gates', 'exec'), scope)
original.raw_checks = scope['raw_checks']
reference_source = original.source


def source():
    return replace(reference_source(), 'fixed18phase native backward',
                   'bounded single-launch native backward with ordered dQ tickets')


original.source = source


def main():
    import sys
    output = Path(sys.argv[sys.argv.index('--output')+1])
    try:
        original.main()
    finally:
        if STATUSES:
            # Each operation uses independent status storage; an earlier failure
            # cannot be erased by a later invocation's initialization.
            statuses = [status.cpu().tolist() for status in STATUSES]
            path = output/'result.json'
            report = json.loads(path.read_text()) if path.exists() else {}
            passed = all(control[1] == 0 for control in statuses)
            report.update(ticket_calls=len(statuses), ticket_statuses=statuses,
                          all_ticket_statuses_passed=passed,
                          diagnostic_only=True)
            if not passed:
                report['complete'] = False
            path.write_text(json.dumps(report, indent=2)+'\n')
            assert passed, 'Ordered native backward reported a bounded-wait failure'


if __name__ == '__main__':
    main()
