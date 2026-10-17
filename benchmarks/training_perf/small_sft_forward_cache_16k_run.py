"""Fixed 16K peer-row successor; all other cache/optimizer contracts retained."""
from pathlib import Path


def rewrite(source):
    edits = [
        ("'../small_sft_forward_cache.py'", "'../small_sft_forward_cache_16k.py'"),
        ('Original head4/head1 R12288 BF16/F32 recipe',
         'Original head4/head1 R16384 BF16/F32 recipe'),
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
        raise ValueError('Peer runner source inverse failed')
    return changed


if __name__ == '__main__':
    path = Path(__file__).with_name('small_sft_forward_cache_run.py')
    exec(compile(rewrite(path.read_text()), __file__ + ':recipe', 'exec'),
         dict(__name__='__main__', __file__=str(path)))
