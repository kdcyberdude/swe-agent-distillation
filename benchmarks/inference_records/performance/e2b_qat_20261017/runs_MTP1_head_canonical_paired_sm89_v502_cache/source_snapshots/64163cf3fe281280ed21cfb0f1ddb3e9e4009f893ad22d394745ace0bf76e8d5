"""Observe the first native setup stages in one private actor, forwarding unchanged."""
from contextlib import contextmanager
from functools import wraps
import hashlib
import json
from pathlib import Path
import resource
import sys
import time

STAGES = ('setup_container_wheels', 'extract_snapshot', 'setup_git_exclude',
          'install_editable_package', 'install_test_dependencies',
          'setup_workspace_test_config', 'setup_baseline_commit')


def _usage():
    values = [resource.getrusage(who) for who in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)]
    return dict(cpu_seconds=sum(v.ru_utime + v.ru_stime for v in values),
        input_blocks=sum(v.ru_inblock for v in values),
        output_blocks=sum(v.ru_oublock for v in values),
        minor_faults=sum(v.ru_minflt for v in values),
        major_faults=sum(v.ru_majflt for v in values))


def _emit(row):
    print(json.dumps(row), file=sys.stderr, flush=True)


@contextmanager
def observe_setup(episode, manager, runner):
    originals = {name: getattr(runner, name) for name in STAGES}
    original_start = manager.start
    had_start = 'start' in vars(manager)
    saved_start = vars(manager).get('start')
    seen = set()

    def wrap(name, function):
        @wraps(function)
        def observed(*args, **kwargs):
            if name in seen:
                return function(*args, **kwargs)
            seen.add(name)
            before = _usage()
            begin = time.monotonic_ns()
            outcome = 'complete'
            try:
                return function(*args, **kwargs)
            except BaseException as error:
                outcome = type(error).__name__
                raise
            finally:
                end = time.monotonic_ns()
                after = _usage()
                _emit(dict(type='setup_stage', episode=Path(episode).name, stage=name,
                    start_ns=begin, end_ns=end, outcome=outcome,
                    resource_deltas={key: after[key] - before[key] for key in before}))
        return observed

    try:
        manager.start = wrap('venv_start', original_start)
        for name, function in originals.items():
            setattr(runner, name, wrap(name, function))
        _emit(dict(type='setup_stage_header', episode=Path(episode).name,
            source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            stages=['venv_start', *STAGES],
            scope='First native setup calls only; process-plus-reaped-child resource deltas. '
                  'No arguments/results captured; no acting-model, tool, grader or arithmetic change.'))
        yield
    finally:
        for name, function in originals.items():
            setattr(runner, name, function)
        if had_start:
            manager.start = saved_start
        else:
            del manager.start
