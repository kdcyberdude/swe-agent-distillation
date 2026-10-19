"""Original current recipe with bounded NVTX phases and no model binary exports."""
from contextlib import contextmanager
from pathlib import Path

from small_sft62_sustained_worker import evidence_only_exports


@contextmanager
def phase_ranges(torch):
    original = torch.profiler.record_function
    @contextmanager
    def record(name, *args, **kwargs):
        with original(name, *args, **kwargs):
            if name in ('SFT/forward', 'SFT/backward', 'SFT/optimizer'):
                with torch.cuda.nvtx.range(name):
                    yield
            else:
                yield
    torch.profiler.record_function = record
    try:
        yield
    finally:
        if torch.profiler.record_function is not record:
            raise RuntimeError('Owned phase annotation changed')
        torch.profiler.record_function = original


if __name__ == '__main__':
    import torch
    import training_state
    source = Path(__file__).with_name('small_sft_compressed_mlp_scratch_profile.py')
    with evidence_only_exports(torch, training_state, {}), phase_ranges(torch):
        exec(compile(source.read_text(), str(source), 'exec'),
             dict(__name__='__main__', __file__=str(source)))
