"""Original native controls and ordered candidates at identical adapter weights."""
from contextlib import contextmanager
import json
import sys

import small_sft_flash_ticket_common_point_binding as ordered
import small_sft_host_cache_common_point_binding as parent
import small_sft_host_cache_control as staging


configure = ordered.configure
configure_sft = parent.configure_sft


class NativeMode(staging.LocalDeterministic):
    def __torch_dispatch__(self, op, types, args=(), kwargs=None):
        if op is self.operation:
            assert not self.torch.are_deterministic_algorithms_enabled()
            self.stats['native_local_backwards'] += 1
        return op(*args, **(kwargs or {}))


@contextmanager
def binding(torch, gemma, **kwargs):
    assert ordered._library is not None
    old_mode, old_candidate = staging.LocalDeterministic, parent.shadow.candidate_scope
    pending, observed = [], {}

    def factory(torch, stats):
        assert not observed
        observed['stats'] = stats
        stats['native_local_backwards'] = 0
        return NativeMode(torch, stats)

    @contextmanager
    def candidate(*args, **options):
        with old_candidate(*args, **options) as state:
            with ordered.TicketMode(torch, observed['stats'], ordered._library, pending):
                yield state

    staging.LocalDeterministic, parent.shadow.candidate_scope = factory, candidate
    active = None
    try:
        with parent.binding(torch, gemma, **kwargs) as state:
            active = parent.shadow._active
            yield state
    finally:
        assert staging.LocalDeterministic is factory and parent.shadow.candidate_scope is candidate
        staging.LocalDeterministic, parent.shadow.candidate_scope = old_mode, old_candidate
        if active is not None:
            residents = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
            statuses, passed = ordered.validate(pending, residents)
            stats = observed['stats']
            counts = len(statuses) == stats['deterministic_local_backwards'] == 84 and stats['native_local_backwards'] == 112
            comparisons = [v for point in active.steps.values() for v in point['comparisons'].values()]
            candidates = [v for point in active.steps.values()
                for label, v in point['comparisons'].items() if label == 'candidate']
            candidate_caps = len(candidates) == 3 and all(v['local']['passed'] and v['reduced']['passed'] for v in candidates)
            path = active.output/f'rank{active.rank}.host-cache-control.json'
            report = json.loads(path.read_text()) if path.exists() else dict(complete=False)
            report.update(local_backward_provider='original_native_controls_ordered_ticket_candidates',
                strict_Torch_determinism=False, ticket_calls=len(statuses), ticket_statuses=statuses,
                all_ticket_statuses_passed=passed, expected_deterministic_local_backwards=84,
                native_local_backwards=stats['native_local_backwards'], expected_native_local_backwards=112,
                counts_passed=counts and stats['saved'] == stats['reused'] == 545,
                candidate_original_adapter_caps_passed=candidate_caps,
                all_comparison_caps_passed=len(comparisons) == 4 and all(v['local']['passed'] and v['reduced']['passed'] for v in comparisons),
                ticket_mode_restored=True, candidate_scope_restored=True,
                scope='Original native local backward for three control passes plus warm native repeat; '
                      'ordered native arithmetic only inside three explicit cached candidate scopes. '
                      'Same weights and original per-adapter limits; host staging and observations are diagnostic. '
                      'No performance, training quality, production memory or MFU qualification.')
            if not passed or not counts:
                report['complete'] = False
            path.write_text(json.dumps(report, indent=2)+'\n')
            if sys.exc_info()[0] is None:
                assert passed and counts and len(comparisons) == 4, 'Incomplete native/ordered comparison'


if __name__ != 'small_sft_flash_ticket_native_common_point_binding':
    from small_sft_flash_ticket_native_common_point_binding import binding, configure, configure_sft
