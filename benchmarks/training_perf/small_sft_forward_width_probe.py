"""Reuse the retained full32K forward screen with only four new R/M choices."""
import inspect
from pathlib import Path

try:
    from . import small_sft_forward_resources_probe as parent
except ImportError:
    import small_sft_forward_resources_probe as parent


def rewrite(source):
    edits = [
        ('import small_sft_forward_resources as candidate',
         'import small_sft_forward_width as candidate'),
        ("native_cases = {'native_w16': (64, 16), 'native_m32w8': (32, 8), 'native_m32w16': (32, 16)}",
         'native_cases = {}'),
    ]
    changed = source
    for before, after in edits:
        if changed.count(before) != 1:
            raise ValueError('Exact retained forward resource screen required')
        changed = changed.replace(before, after, 1)
    inverse = changed
    for before, after in reversed(edits):
        inverse = inverse.replace(after, before, 1)
    if inverse != source:
        raise ValueError('Contraction-width screen source inverse failed')
    return changed


def main():
    scope = {**vars(parent), '__doc__': __doc__}
    exec(compile(rewrite(inspect.getsource(parent.main)), str(Path(__file__)) + ':probe', 'exec'), scope)
    scope['main']()


if __name__ == '__main__':
    main()
