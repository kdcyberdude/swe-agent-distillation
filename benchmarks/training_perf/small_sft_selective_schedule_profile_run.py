"""Same-cohort all-rank diagnostic of the selective receiver schedule."""
from pathlib import Path


def rewrite(source):
    before = 'import small_sft_unbind_run as recipe'
    after = 'import small_sft_selective_schedule_run as recipe'
    if source.count(before) != 1:
        raise ValueError('Exact qualified all-rank profile worker required')
    changed = source.replace(before, after, 1)
    if changed.replace(after, before, 1) != source:
        raise ValueError('Selective all-rank profile source inverse failed')
    return changed


if __name__ == '__main__':
    path = Path(__file__).with_name('small_sft_unbind_profile_run.py')
    exec(compile(rewrite(path.read_text()), __file__+':profile', 'exec'),
         dict(__name__='__main__', __file__=str(path)))
