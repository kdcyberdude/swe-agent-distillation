"""Original narrow-cache/zero-wide-replay recipe plus sparse attention QK replay."""
from pathlib import Path

import small_sft_zero_reconstruction_run as parent


def rewrite(source):
    changed = parent.rewrite(source)
    before = "'small_sft_util50_head_selected.py'"
    after = "'../small_sft_sparse_score_selected.py'"
    if changed.count(before) != 1:
        raise ValueError('Exact current head4/head1 runner required')
    selected = changed.replace(before, after, 1)
    if selected.replace(after, before, 1) != changed:
        raise ValueError('Sparse attention runner source inverse failed')
    return selected


if __name__ == '__main__':
    path = Path(__file__).with_name('small_sft_forward_cache_run.py')
    exec(compile(rewrite(path.read_text()), __file__ + ':recipe', 'exec'),
         dict(__name__='__main__', __file__=str(path)))
