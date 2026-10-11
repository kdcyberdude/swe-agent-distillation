"""Expose the original snapshot API for the unchanged fresh TRAIN43 collector.

The v1 outer template path was not the snapshot SOURCE and did not expose
UPSTREAM. This leaf delegates the original algorithm and exports native fields.
"""
import hashlib
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE/'baseline32k-small-grpo-task43-binder-v1.py'
PREVIOUS_SHA = 'a90f9cd63337294b8ebc46d3e96708179087e85b22711452b7c4f6df7724a596'
_MODULE = None


def module():
    global _MODULE
    if _MODULE is None:
        if hashlib.sha256(PREVIOUS.read_bytes()).hexdigest() != PREVIOUS_SHA:
            raise ValueError('Frozen task43 binding changed')
        spec = importlib.util.spec_from_file_location('_task43_snapshot_api_v2_basis', PREVIOUS)
        previous = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(previous)
        _MODULE = previous.module()
    return _MODULE


SOURCE = module().SOURCE
UPSTREAM = module().UPSTREAM


def create_entry():
    entry = module().create_entry()
    if entry._TASK43_EPISODE != PREVIOUS:
        raise ValueError('Original task43 snapshot load seam changed')
    entry._TASK43_EPISODE = Path(__file__).resolve()
    return entry


def task_gate(packet): return module().task_gate(packet)
def module_source(): return module().module_source()
def verify_snapshot_reset(*args, **kwargs): return module().verify_snapshot_reset(*args, **kwargs)
def bind_runner(runner): return module().bind_runner(runner)
def classify(**kwargs): return module().classify(**kwargs)
def source_links(run_dir): return module().source_links(run_dir)


if __name__ == '__main__':
    print('{"default_off":true,"GPU_Docker_framework_calls":0,"task43_actor_outcomes":0}')
