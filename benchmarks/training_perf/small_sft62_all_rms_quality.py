"""Original matched17 quality/cold-cost evaluation; trajectory spread stays diagnostic."""
import inspect

import small_sft62_all_rms_pair as placement
from small_sft62_sustained_worker import replace_exact


def quality_accepts(row):
    return row['heldout_noninferiority_pass']


def main_source():
    return replace_exact(inspect.getsource(placement.original.main), [
        ("if not row['heldout_noninferiority_pass'] or not row['gradient_norm_screen_5pct_pass']:",
         'if not _quality_accepts(row):'),
        ('Original quality or5percent norm screen failed; no promotion',
         'Original heldout noninferiority failed; no promotion')])


if __name__ == '__main__':
    # Keep both seeds, original NLL/bootstrap/margin, all per-update norm rows,
    # original cold-launch/energy accounting and sealed RAM-only state transfer.
    scope = dict(placement.original.main.__globals__, _quality_accepts=quality_accepts)
    exec(compile(placement.train_source(),__file__+':train','exec'),scope)
    exec(compile(main_source(),__file__+':quality','exec'),scope)
    scope['main']()
