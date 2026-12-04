"""Use the original immutable-event ledger with a native completion-query thread."""
import hashlib
import threading
import time


def completion_class(extension):
    class CompletionObserver:
        def __init__(self, *, enabled=False, interval_seconds=.002, maximum_events=65536):
            if enabled is not True or not 0 < interval_seconds <= .01 or not 1 <= maximum_events <= 65536:
                raise ValueError('Explicit bounded completion observer required')
            self.interval, self.maximum_events = interval_seconds, maximum_events
            self.lock, self.stopped = threading.RLock(), threading.Event()
            self.events, self.rows = [], []
            self._submitted_rows, self._live_indices = {}, []
            self.backend = extension.Watch(interval_seconds, maximum_events)

        def submit(self, event, *, before_record_ns, after_record_ns, metadata):
            with self.lock:
                if (self.stopped.is_set() or id(event) in self._submitted_rows
                        or not 0 < before_record_ns <= after_record_ns <= time.monotonic_ns()
                        or not event.cuda_event or len(self.rows) >= self.maximum_events):
                    raise ValueError('One actual distinct recorded event inside capacity required')
                index = self.backend.add(int(event.cuda_event), before_record_ns, after_record_ns)
                if index != len(self.rows):
                    raise RuntimeError('Native/Python immutable event index mismatch')
                row = dict(metadata=dict(metadata), before_record_ns=before_record_ns,
                    after_record_ns=after_record_ns, completion_lower_ns=before_record_ns,
                    completion_upper_ns=None, query_count=0, maximum_query_gap_ns=0,
                    last_query_before_ns=None, last_not_ready_before_ns=None, error=None)
                self.events.append(event)
                self.rows.append(row)
                self._submitted_rows[id(event)] = row
                self._live_indices.append(index)

        def refresh_active(self, *, include_pending=False):
            with self.lock:
                indices = self._live_indices
                values = (list(zip(indices,self.backend.snapshot(indices))) if include_pending
                          else self.backend.completed(indices))
                completed = set()
                for index, value in values:
                    lower, upper, first, before, after, gap, count, not_ready, error = value
                    row, event = self.rows[index], self.events[index]
                    error_text = 'cuEventQuery error '+str(error) if error else None
                    row.update(completion_lower_ns=lower, completion_upper_ns=upper or None,
                        query_count=count, maximum_query_gap_ns=gap,
                        last_query_before_ns=before or None,
                        last_not_ready_before_ns=lower if not_ready else None, error=error_text)
                    event.first_before_ns = first or None
                    event.last_before_ns, event.last_after_ns = before or None, after or None
                    event.maximum_gap_ns, event.count, event.not_ready_count = gap, count, not_ready
                    event.error = error_text
                    if upper or error:
                        completed.add(index)
                if completed:
                    self._live_indices = [i for i in indices if i not in completed]

        def close(self, *, drain_seconds=.5):
            try:
                self.backend.close(drain_seconds)
                self.refresh_active(include_pending=True)
            finally:
                self.stopped.set()
            return dict(records=[dict(row) for row in self.rows], observer_stopped=True,
                interval_seconds=self.interval, device_timestamp_conversion=False, added_CUDA_fences=0,
                actual_GPU_semantics_qualified=False, loaded_overhead_qualified=False,
                unknown_records=sum(row['completion_upper_ns'] is None for row in self.rows))
    return CompletionObserver


def install(query, extension, extension_path):
    query.core.CompletionObserver = completion_class(extension)
    original_active = query.Observer.active_snapshot
    original_pending = query.Observer.pending_snapshot
    original_snapshot = query.Observer.snapshot

    def active(self):
        self.poller.refresh_active()
        return original_active(self)
    def pending(self):
        self.poller.refresh_active()
        return original_pending(self)
    def snapshot(self):
        self.poller.refresh_active()
        return original_snapshot(self)
    query.Observer.active_snapshot = active
    query.Observer.pending_snapshot = pending
    query.Observer.snapshot = snapshot
    policy = dict(event_query_backend='Native thread cuEventQuery, CLOCK_MONOTONIC before/after; no Python polling thread',
        native_extension_sha256=hashlib.sha256(extension_path.read_bytes()).hexdigest(),
        native_query_context='Push the existing Torch context on query thread; pop after joined stop')
    query.POLICY.update(policy)
    for function in vars(query.Observer).values():
        previous = getattr(function, '__globals__', {}).get('POLICY')
        if isinstance(previous, dict):
            previous.update(policy)


def install_controller(controller, extension, extension_path):
    # ingress was source-transformed with a copied global scope. Its actual
    # loader, rather than the module's later load attribute, owns this seam.
    scope = controller.base.Bridge.ingress.__globals__
    original = scope['load']
    def observed(source, name):
        value = original(source, name)
        if source.name == 'small_sft20_fine_observer_v2.py':
            install(value.query, extension, extension_path)
        return value
    scope['load'] = observed
