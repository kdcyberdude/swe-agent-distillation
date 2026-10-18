"""Fixed R12288 narrow-context cache and wide zero-row replay worker."""
from pathlib import Path


def rewrite(source):
    edits = [
        ("'../small_sft_forward_cache.py'", "'../small_sft_zero_reconstruction_binding.py'"),
        ('bounded actual-forward INT8 context',
         'narrow-only INT8 context plus wide zero-row gate/up replay; requested FP32 references cover every chunk of the first warmup'),
    ]
    changed = source
    for before, after in edits:
        if changed.count(before) != 1:
            raise ValueError('Exact qualified actual-forward runner required')
        changed = changed.replace(before, after, 1)
    inverse = changed
    for before, after in reversed(edits):
        inverse = inverse.replace(after, before, 1)
    if inverse != source:
        raise ValueError('Zero-row runner source inverse failed')
    return changed


if __name__ == '__main__':
    path = Path(__file__).with_name('small_sft_forward_cache_run.py')
    exec(compile(rewrite(path.read_text()), __file__ + ':recipe', 'exec'),
         dict(__name__='__main__', __file__=str(path)))
