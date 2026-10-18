"""Retained full-length bracketed forward screen for one inner-loop hint."""
import inspect

import small_sft_forward_resources_probe as parent


def rewrite(source):
    for before, after in [
        ('import small_sft_forward_resources as candidate',
         'import small_sft_forward_pipeline as candidate'),
        ("native_cases = {'native_w16': (64, 16), 'native_m32w8': (32, 8), 'native_m32w16': (32, 16)}",
         'native_cases = {}'),
    ]:
        if source.count(before) != 1:
            raise ValueError('Exact retained full-length forward screen required')
        source = source.replace(before, after, 1)
    return source


if __name__ == '__main__':
    scope = {**vars(parent), '__doc__':__doc__}
    exec(compile(rewrite(inspect.getsource(parent.main)), __file__+':probe', 'exec'), scope)
    scope['main']()
