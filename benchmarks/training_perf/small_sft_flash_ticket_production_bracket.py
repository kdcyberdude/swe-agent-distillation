"""Provisional original-native / ordered-cache / original-native timing bracket."""
from pathlib import Path
import inspect as inspect_source
import sys

import small_sft_projection_bracket as parent


def inspect(folder, cached):
    report = parent.inspect(folder, cached)
    for rank in range(6):
        stats = parent.read(folder/f'rank{rank}.ordered-local.json')
        assert stats['complete'] and stats['all_statuses_passed'] and stats['pending_calls'] == 0
        assert stats['enabled'] == cached and not stats['production_qualified']
        expected = 28*(parent.UPDATES+1) if cached else 0
        assert stats['calls'] == stats['checked_backwards'] == expected
        assert stats['checked_updates'] == (parent.UPDATES+1 if cached else 0)
        report['ranks'][rank]['ordered_local'] = stats
    return report


def source():
    original = Path(parent.__file__).read_text()
    edits = [
        (inspect_source.getsource(parent.inspect), '# The wrapper supplies its inspector.\n'),
        ("worker = 'small_sft_projection_cache_run.py' if cached else 'small_sft_residual_rms_model_run.py'",
         "worker = 'small_sft_flash_ticket_production_run.py'"),
        ("'--compressible-extension', str(args.compressible_extension)]",
         "'--compressible-extension', str(args.compressible_extension), '--ticket-build', str(_ticket_build)]\n        if cached:\n            command += ['--ordered-local', '--projection-cache']"),
        ('dict(passed=True, eligible=eligible, cohorts=cohorts,',
         'dict(passed=True, eligible=False, original_screens_passed=eligible, numerical_qualified=False, cohorts=cohorts,'),
        ("scope='Fresh complete-model7-update native/candidate/native bracket, original37.289ms floor and5percent normtrajectory screens. '",
         "scope='PROVISIONAL original-native/ordered-projector-cache/original-native7-update bracket. Original37.289ms floor and5percent norm screens retained. '")]
    changed = original
    for before, after in edits:
        assert changed.count(before) == 1, before
        changed = changed.replace(before, after)
    inverse = changed
    for before, after in reversed(edits):
        inverse = inverse.replace(after, before)
    assert inverse == original
    return changed


if __name__ == '__main__':
    option = sys.argv.index('--ticket-build')
    build = Path(sys.argv[option+1])
    del sys.argv[option:option+2]
    namespace = {**vars(parent), '__name__':'__main__', '__file__':__file__,
                 'inspect':inspect, '_ticket_build':build}
    exec(compile(source(), __file__+':provisional-controller', 'exec'), namespace)
