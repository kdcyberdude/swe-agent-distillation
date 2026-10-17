"""Bounded timing/native-difference screen for compressed numerator state."""
import inspect
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'benchmarks/training_perf'))
import small_sft_forward_resources_probe as parent
import small_sft_forward_state as candidate


def main():
    source = inspect.getsource(parent.main)
    edits = [('import small_sft_forward_resources as candidate', 'candidate = _state_candidate'),
             ("native_cases = {'native_w16': (64, 16), 'native_m32w8': (32, 8), 'native_m32w16': (32, 16)}", 'native_cases = {}')]
    changed = source
    for before, after in edits:
        if changed.count(before) != 1:
            raise ValueError('Exact bounded forward resource probe required')
        changed = changed.replace(before, after, 1)
    inverse = changed
    for before, after in reversed(edits):
        inverse = inverse.replace(after, before, 1)
    if inverse != source:
        raise ValueError('State probe source inverse failed')
    scope = {**vars(parent), '_state_candidate': candidate, '__doc__': __doc__}
    exec(compile(changed, __file__+':screen', 'exec'), scope)
    scope['main']()


if __name__ == '__main__':
    main()
