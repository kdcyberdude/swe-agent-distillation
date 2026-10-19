from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

from small_sft62_profile_worker import phase_ranges
from small_sft62_profile import command
from small_sft_compressed_mlp_scratch_nsys import command as original_command


def test_phase_ranges_restore_and_preserve_original_context():
    events = []
    @contextmanager
    def record(name, *args, **kwargs):
        events.append(('original', name, args, kwargs))
        try:
            yield
        finally:
            events.append(('original_exit', name))
    @contextmanager
    def nvtx(name):
        events.append(('nvtx', name))
        try:
            yield
        finally:
            events.append(('nvtx_exit', name))
    torch = SimpleNamespace(profiler=SimpleNamespace(record_function=record),
        cuda=SimpleNamespace(nvtx=SimpleNamespace(range=nvtx)))
    try:
        with phase_ranges(torch):
            with torch.profiler.record_function('other', 'arg', category=1):
                pass
            with torch.profiler.record_function('SFT/backward'):
                raise LookupError('Unwind original phase')
    except LookupError:
        pass
    assert torch.profiler.record_function is record
    assert events == [('original', 'other', ('arg',), {'category':1}),
        ('original_exit', 'other'), ('original', 'SFT/backward', (), {}),
        ('nvtx', 'SFT/backward'), ('nvtx_exit', 'SFT/backward'), ('original_exit', 'SFT/backward')]


def test_exact_recipe_and_diagnostic_command():
    root, extension, output = Path('/repo'), Path('/extension'), Path('/out')
    original = original_command(root, extension, output)
    candidate = command(root, extension, output)
    assert [v.replace('small_sft62_profile_worker.py', 'small_sft_compressed_mlp_scratch_profile.py')
            for v in candidate] == original
    assert '--sample=none' in candidate and '--cpuctxsw=none' in candidate
    assert '--trace=cuda,nvtx' in candidate and '--nproc-per-node=6' in candidate
