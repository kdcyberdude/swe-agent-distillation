"""Reuse the qualified frozen replay binding with exclusively BF16/F32 MLP products."""
from contextlib import contextmanager
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


@contextmanager
def binding(torch, gemma, *, enabled=False):
    base = load(HERE / 'small_sft50_half_epilogues_scale_mlp.py', 'bf16_replay_parent')
    original = base.load
    base.load = lambda path, name: load(HERE / 'small_sft_util50_bf16_epilogues.py', name) if path.name == 'small_sft50_half_epilogues_scale.py' else original(path, name)
    with base.binding(torch, gemma, enabled=enabled) as state:
        yield state
