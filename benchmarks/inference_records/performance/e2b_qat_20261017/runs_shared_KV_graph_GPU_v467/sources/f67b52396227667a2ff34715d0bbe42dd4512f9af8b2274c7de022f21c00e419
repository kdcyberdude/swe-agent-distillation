"""Partition ordered main-stream phase events without summing nested spans."""
import math
from collections import Counter

ORDER = ('execute_begin', 'target_begin', 'execute_end', 'sample_begin',
         'head_begin', 'head_end', 'propose_begin', 'propose_end', 'sample_end')


def admit_capacity(reported_maximum, batch):
    if not math.isfinite(reported_maximum) or reported_maximum < batch * 1.15:
        raise ValueError('Native full32K KV capacity lacks the declared15percent batch headroom')


def readout(profile, full_batch):
    groups = {}
    modes = Counter()
    excluded = []
    for row in profile['frames']:
        if row['failed'] or not set(ORDER) <= row['event_ms'].keys():
            raise ValueError('Incomplete or failed native phase frame')
        event = row['event_ms']
        values = [event[key] for key in ORDER]
        if any(not math.isfinite(value) or value < 0 for value in values):
            raise ValueError('Invalid CUDA event interval')
        # CUDA event elapsed times are floating point milliseconds. This only
        # tolerates rounding at interval boundaries, not missing/reversed work.
        if any(left > right + .0001 for left, right in zip(values, values[1:])):
            raise ValueError('Native phase events are not ordered on one stream')
        if row.get('physical_page_probe_excluded'):
            excluded.append(row['index'])
            continue
        spans = dict(prepare_ms=event['target_begin'] - event['execute_begin'],
            target_ms=event['execute_end'] - event['target_begin'],
            head_verifier_ms=event['head_end'] - event['head_begin'],
            proposer_ms=event['propose_end'] - event['propose_begin'],
            total_ms=event['sample_end'] - event['execute_begin'])
        spans['other_ms'] = spans['total_ms'] - sum(spans[key] for key in
            ('prepare_ms', 'target_ms', 'head_verifier_ms', 'proposer_ms'))
        if spans['other_ms'] < -.0001 or spans['total_ms'] <= 0:
            raise ValueError('Overlapping or empty phase accounting')
        labels = ['all']
        if not row['has_prefill']:
            labels.append('decode')
            if row['num_reqs'] == full_batch:
                labels.append('decode_full_batch')
        for label in labels:
            group = groups.setdefault(label, dict(frames=0, milliseconds={key: 0. for key in spans}))
            group['frames'] += 1
            for key, value in spans.items():
                group['milliseconds'][key] += value
        modes[(row['target_full_graph'], row.get('draft_path'), row.get('draft_graph_mode'))] += 1
    if 'decode_full_batch' not in groups:
        raise ValueError('No complete full-batch near32K decode phase evidence')
    for group in groups.values():
        duration = group['milliseconds']['total_ms']
        group['phase_percent'] = {key: 100 * value / duration
            for key, value in group['milliseconds'].items() if key != 'total_ms'}
    return dict(groups=groups, excluded_probe_frames=excluded,
        graph_modes=[dict(target_full=key[0], draft_path=key[1], draft_mode=key[2], frames=count)
                     for key, count in modes.items()],
        scope='Disjoint ordered main-stream intervals only. Phases include CPU submission gaps; '
              'the target interval ends at execute_model return, and head includes logits plus '
              'sampling/verification. Concurrent output-copy completion and whole-job startup '
              'are outside these sums. A phase percentage is not removable time or useful MFU.')
