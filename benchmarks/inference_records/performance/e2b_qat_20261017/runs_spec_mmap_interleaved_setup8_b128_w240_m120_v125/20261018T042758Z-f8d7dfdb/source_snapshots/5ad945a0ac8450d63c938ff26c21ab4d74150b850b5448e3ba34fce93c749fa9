"""Bound concurrent native workspace setup while leaving actor inference unrestricted."""
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import sys
import time


@contextmanager
def limit_setup(episode, slots):
    from swegemma.harness import agent_runner
    if type(slots) is not int or slots < 1:
        raise ValueError('Setup slots must be a positive integer')
    directory = Path(episode).parents[1] / 'setup_slots'
    directory.mkdir(exist_ok=True)
    descriptor = None
    acquired = False
    slot = os.getpid() % slots
    original_start = agent_runner.setup_container_wheels
    original_finish = agent_runner.setup_baseline_commit

    def release():
        nonlocal descriptor, acquired
        if descriptor is not None:
            os.close(descriptor)
            descriptor = None
            event('released', held=acquired)
            acquired = False

    def event(state, **extra):
        print(json.dumps(dict(type='setup_admission', event=state, pid=os.getpid(),
            slot=slot, slots=slots, monotonic_ns=time.monotonic_ns(), **extra)), file=sys.stderr, flush=True)

    def start(*args, **kwargs):
        nonlocal descriptor, acquired
        if descriptor is not None:
            raise RuntimeError('Workspace setup gate entered twice')
        # Each actor opens its own file description after fork. Blocking flock
        # sleeps in the kernel; no polling or shared Python thread is needed.
        descriptor = os.open(directory / str(slot), os.O_RDONLY | os.O_CREAT, 0o600)
        try:
            event('waiting')
            fcntl.flock(descriptor, fcntl.LOCK_EX)
            acquired = True
            event('acquired')
            return original_start(*args, **kwargs)
        except BaseException:
            release()
            raise

    def finish(*args, **kwargs):
        try:
            return original_finish(*args, **kwargs)
        finally:
            release()

    agent_runner.setup_container_wheels = start
    agent_runner.setup_baseline_commit = finish
    try:
        yield
    finally:
        release()
        agent_runner.setup_container_wheels = original_start
        agent_runner.setup_baseline_commit = original_finish
