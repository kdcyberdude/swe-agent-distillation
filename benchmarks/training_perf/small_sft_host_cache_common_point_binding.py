"""Three common-weight points with host caches and native deterministic locals."""
from contextlib import contextmanager
import json

import small_sft_common_point as shadow
import small_sft_host_cache_control as staging


configure_sft = shadow.configure_sft


@contextmanager
def binding(torch, gemma, **kwargs):
    with shadow.binding(torch, gemma, **kwargs) as state:
        active = shadow._active
        with staging.binding(torch, state) as stats:
            try:
                yield state
            finally:
                points = sorted(active.steps)
                rows = [comparison for step in active.steps.values()
                        for comparison in step['comparisons'].values()]
                complete = points == [0, 1, 2]
                exact = complete and all(row['loss_difference'] == 0 and
                    row['local']['exact_parameters'] == row['reduced']['exact_parameters'] == 100
                    for row in rows)
                report = dict(complete=complete, exact=exact, repetitions=points,
                    comparison_count=len(rows), host_cache=stats,
                    expected_full_backward_passes=7, expected_deterministic_local_backwards=196,
                    original_eight_point_summary_applicable=False,
                    scope='Warm+2 native updates; candidate passes at the exact same weights before each native optimizer step, '
                          'plus native repeat at warm. Seven full forward/backwards. Cached MLP and projection outputs '
                          'stage in RAM and restore exact bytes; original native strict deterministic local backward only. '
                          'All full natural-document products/objective/Adam remain. No performance, heldoutquality, '
                          'production-backend or MFU promotion. Original shadow summary expects8points; this protocol requires3.')
                path = active.output/f'rank{active.rank}.host-cache-control.json'
        report['host_cache'] = dict(stats)
        report['counts_passed'] = stats['deterministic_local_backwards'] == 196 and stats['saved'] == stats['reused'] == 545
        path.write_text(json.dumps(report, indent=2)+'\n')
