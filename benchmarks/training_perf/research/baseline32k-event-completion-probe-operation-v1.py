"""Default-off loaded completion envelopes; original earned contraction bodies."""
import importlib.util
from pathlib import Path
import statistics
import time

HERE = Path(__file__).resolve().parent
PREFIX = 'baseline32k-event-completion-probe-'


def load(name, filename):
    spec = importlib.util.spec_from_file_location(name, HERE/filename)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module); return module


old = load('completion_earned_contraction', 'baseline32k-large-attention-fused-op-contraction-v1.py')
observer_module = load('completion_scalar_observer', 'baseline32k-event-completion-observer-v1.py')
POLICY = old.POLICY
LIMITS = dict(old.LIMITS, worker_seconds=30, queue_seconds=45,
    decision='Screen recorded-event thread progress and separate matched overhead; no kernel or600 qualification.')
OBSERVER_POLICY = dict(repeats=3, interval_seconds=.0005, maximum_events=2,
    maximum_queries_per_event=128, maximum_initial_query_latency_ns=10_000_000,
    maximum_query_gap_ns=10_000_000, maximum_completion_width_ns=10_000_000,
    required_not_ready_end_witness_per_family=True, median_host_overhead_ratio_max=1.10,
    median_CUDA_overhead_ratio_max=1.10, maximum_pair_overhead_ratio_max=1.25,
    thread_join_required=True, missing_error_overflow_or_reversal='unknown/reject',
    clock='CLOCK_MONOTONIC nanoseconds; no device clock conversion',
    scope='Two earned operation fixtures only; under-training,600 coverage and quality remain unknown.')
FAMILIES = ('native_serial', 'original_fused64x64w8')
UNSTOPPED = []  # Strong ownership until worker process cleanup; never resume capture.
RETAINED_EVENTS = []  # No event destruction or handle recycling during this screen.


class QueryWitness:
    """One actual event query per observer call; bounded scalar witnesses."""
    def __init__(self, event):
        self.event, self.queries, self.overflow = event, [], False

    @property
    def cuda_event(self):
        return self.event.cuda_event

    def query(self):
        before = time.monotonic_ns()
        try:
            ready = self.event.query()
            after = time.monotonic_ns()
            row = dict(before_ns=before, after_ns=after, ready=bool(ready), error=None)
        except Exception as error:
            after = time.monotonic_ns()
            row = dict(before_ns=before, after_ns=after, ready=None,
                error=type(error).__name__+': '+str(error))
            self.retain(row)
            raise
        self.retain(row)
        return ready

    def retain(self, row):
        if len(self.queries) < OBSERVER_POLICY['maximum_queries_per_event']:
            self.queries.append(row)
        else:
            self.overflow = True


def assess_marker(row, queries, overflow):
    reasons = []
    lower, upper = row['completion_lower_ns'], row['completion_upper_ns']
    initial = None if not queries else queries[0]['before_ns']-row['after_record_ns']
    gaps = [b['before_ns']-a['before_ns'] for a,b in zip(queries,queries[1:])]
    gap = max(gaps, default=0)
    width = None if upper is None else upper-lower
    if not queries or row['error'] or upper is None or overflow:
        reasons.append('missing/error/query-overflow')
    if upper is not None and not 0 < row['before_record_ns'] <= row['after_record_ns'] <= upper:
        reasons.append('record/completion order')
    if width is not None and not 0 <= width <= OBSERVER_POLICY['maximum_completion_width_ns']:
        reasons.append('completion width')
    if initial is not None and not 0 <= initial <= OBSERVER_POLICY['maximum_initial_query_latency_ns']:
        reasons.append('initial query latency')
    if gap > OBSERVER_POLICY['maximum_query_gap_ns']:
        reasons.append('query gap')
    if any(q['error'] or not 0 < q['before_ns'] <= q['after_ns'] for q in queries):
        reasons.append('query error/order')
    return dict(passed=not reasons, reasons=reasons, initial_query_latency_ns=initial,
        actual_maximum_query_gap_ns=gap, completion_width_ns=width,
        not_ready_observed=any(q['ready'] is False for q in queries),
        query_wrapper_overflow=overflow, actual_query_witnesses=queries,
        completion_envelope=row, placement_scope='Actual event ordered stream only')


def run(torch, dh, dl, ph, pl, q, g, *, fixture_record, enabled=False, counter_evidence=None):
    if enabled is not True or fixture_record.get('label') not in ('full256','tail'):
        raise RuntimeError('Explicit root admission and both unchanged earned cases required')
    if UNSTOPPED:
        return dict(status='diagnostic_failed',observer_screen_pass=False,
            reason='Earlier query thread did not stop; subsequent work unobserved',
            peak_reserved_bytes=torch.cuda.max_memory_reserved(dh.device),full600_qualified=False)
    impl = old.candidate()
    fused = impl.contraction(torch, impl.bind_kernel())
    functions = dict(native_serial=lambda: old.native_serial(torch,dh,dl,ph,pl,q,g),
        original_fused64x64w8=lambda: fused(dh,dl,ph,pl,q,g))
    deadline = time.monotonic()+LIMITS['worker_seconds']
    stream = torch.cuda.current_stream(dh.device)
    if torch.cuda.is_current_stream_capturing():
        raise ValueError('Uncaptured original current stream required')
    torch.cuda.reset_peak_memory_stats(dh.device)
    pairs, warmups = {}, {}

    def batch(family, mode):
        if time.monotonic() >= deadline:
            raise TimeoutError('Bounded loaded event screen')
        torch.cuda.synchronize(dh.device)  # Original operation pre-fence.
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        RETAINED_EVENTS.extend((begin,end))
        whole_start = time.monotonic_ns()
        observer = observer_module.CompletionObserver(enabled=True,
            interval_seconds=OBSERVER_POLICY['interval_seconds'], maximum_events=2) if mode=='observer' else None
        wrappers = [QueryWitness(begin), QueryWitness(end)]
        capture, value = None, None
        brackets = []
        try:
            before = time.monotonic_ns(); begin.record(stream); after = time.monotonic_ns()
            brackets.append((before,after))
            start = time.perf_counter()
            if observer:
                observer.submit(wrappers[0], before_record_ns=before, after_record_ns=after,
                    metadata=dict(family=family, marker='begin', handle=int(begin.cuda_event),
                        stream=int(stream.cuda_stream), device=str(begin.device), generation=1))
            value = functions[family]()
            before = time.monotonic_ns(); end.record(stream); after = time.monotonic_ns()
            brackets.append((before,after))
            if observer:
                observer.submit(wrappers[1], before_record_ns=before, after_record_ns=after,
                    metadata=dict(family=family, marker='end', handle=int(end.cuda_event),
                        stream=int(stream.cuda_stream), device=str(end.device), generation=1))
            fence_before = time.monotonic_ns()
            torch.cuda.synchronize(dh.device)  # Original operation post-fence.
            fence_after = time.monotonic_ns()
            host = time.perf_counter()-start
            cuda = begin.elapsed_time(end)/1000
        finally:
            if observer is not None:
                capture = observer.close(drain_seconds=.5)
                if not capture['observer_stopped']:
                    UNSTOPPED.append((observer,wrappers))
        del value
        if torch.cuda.max_memory_reserved(dh.device) > LIMITS['GPU_peak_reserved_bytes']:
            raise MemoryError('Original four-GiB allocation cap')
        markers = [] if capture is None else [assess_marker(row, wrapper.queries, wrapper.overflow)
            for row,wrapper in zip(capture['records'],wrappers)]
        identity_ok = capture is None or (len(markers)==2
            and begin.cuda_event != end.cuda_event
            and len({int(event.cuda_event) for event in RETAINED_EVENTS})==len(RETAINED_EVENTS)
            and all(m['completion_envelope']['metadata']['stream']==int(stream.cuda_stream) for m in markers)
            and str(begin.device)==str(end.device)==str(dh.device))
        return dict(mode=mode, host_seconds=host, CUDA_event_seconds=cuda,
            whole_lifecycle_seconds=(time.monotonic_ns()-whole_start)/1e9,
            original_post_fence_before_ns=fence_before, original_post_fence_after_ns=fence_after,
            actual_record_brackets=brackets, marker_results=markers,
            observer_stopped=capture is None or capture['observer_stopped'],
            clock_screen_pass=capture is None or (capture['observer_stopped'] and identity_ok and all(m['passed'] for m in markers)),
            same_stream_order_identity_verified=identity_ok,
            fences_per_batch=2, added_CUDA_fences=0)

    for family in FAMILIES:
        if UNSTOPPED:
            pairs[family] = dict(screen_pass=False,reason='Prior query thread not stopped; no further measured work')
            continue
        warmups[family] = batch(family,'control')
        family_pairs = []
        for repeat in range(OBSERVER_POLICY['repeats']):
            order = ('control','observer') if repeat%2==0 else ('observer','control')
            values = {mode:batch(family,mode) for mode in order}
            a,b = values['control'],values['observer']
            ratios = dict(host=b['host_seconds']/a['host_seconds'], CUDA=b['CUDA_event_seconds']/a['CUDA_event_seconds'])
            family_pairs.append(dict(order=list(order), control=a, observer=b, overhead_ratios=ratios))
            if UNSTOPPED:
                break
            if all(r > OBSERVER_POLICY['maximum_pair_overhead_ratio_max'] for r in ratios.values()):
                break
        host_ratio = statistics.median(p['overhead_ratios']['host'] for p in family_pairs)
        cuda_ratio = statistics.median(p['overhead_ratios']['CUDA'] for p in family_pairs)
        clock_ok = all(p['observer']['clock_screen_pass'] for p in family_pairs)
        not_ready = any(m['not_ready_observed'] for p in family_pairs for m in p['observer']['marker_results']
            if m['completion_envelope']['metadata']['marker']=='end')
        overhead_ok = host_ratio <= OBSERVER_POLICY['median_host_overhead_ratio_max'] and cuda_ratio <= OBSERVER_POLICY['median_CUDA_overhead_ratio_max'] and all(
            max(p['overhead_ratios'].values()) <= OBSERVER_POLICY['maximum_pair_overhead_ratio_max'] for p in family_pairs)
        pairs[family] = dict(pairs=family_pairs, median_host_overhead_ratio=host_ratio,
            median_CUDA_overhead_ratio=cuda_ratio, end_not_ready_witness_observed=not_ready,
            clock_screen_pass=clock_ok and not_ready, overhead_screen_pass=overhead_ok,
            screen_pass=clock_ok and not_ready and overhead_ok and len(family_pairs)==OBSERVER_POLICY['repeats'])
    passed = all(v['screen_pass'] for v in pairs.values())
    return dict(schema='baseline32k_event_completion_loaded_result_v1',
        status='provisional_contraction_screen_pass' if passed else 'diagnostic_failed',
        observer_screen_pass=passed, fixture_record=fixture_record, policy=POLICY,
        observer_policy=OBSERVER_POLICY, limits=LIMITS, warmups=warmups, families=pairs,
        original_native_and_fused_arithmetic_unchanged=True, numerical_checks_repeated=False,
        peak_reserved_bytes=torch.cuda.max_memory_reserved(dh.device), numerical_qualified=False,
        loaded_overhead_qualified=False, under_training_clock_qualified=False, full600_qualified=False,
        pilot_quality_qualified=False, useful_MFU=None, added_CUDA_fences=0,
        scope='Separate short operation-only observer overhead/clock screen; no revised kernel timings or training qualification.')


if __name__=='__main__':
    print('{"default_off":true,"framework_imports":0,"GPU_calls":0,"fixture_payload_reads":0}')
