"""Default-off host completion envelopes for already recorded CUDA events.

No CUDA imports, event creation, stream changes or fences. Conversion of device
timestamps is unnecessary: NOT_READY and SUCCESS bracket actual completion.
Use distinct uncaptured, unreused events whose stream orders the counted work.
"""
import copy
import threading
import time


class CompletionObserver:
    def __init__(self, *, enabled=False, interval_seconds=0.0005, maximum_events=4096):
        if not enabled:
            raise ValueError('Explicit operation-level observer admission required')
        if not 0 < interval_seconds <= 0.01 or not 1 <= maximum_events <= 4096:
            raise ValueError('Bounded polling and ticket capacity required')
        self.interval = interval_seconds
        self.maximum_events = maximum_events
        self.lock = threading.Lock()
        self.stopped = threading.Event()
        self.rows = []
        self.events = []
        self.thread = threading.Thread(target=self._poll, name='CUDA-completion-envelopes', daemon=True)
        self.thread.start()

    def submit(self, event, *, before_record_ns, after_record_ns, metadata):
        if not 0 < before_record_ns <= after_record_ns <= time.monotonic_ns():
            raise ValueError('Actual host record brackets required')
        if not event.cuda_event:
            raise ValueError('Publish only an already recorded event')
        with self.lock:
            if self.stopped.is_set() or len(self.rows) >= self.maximum_events:
                raise ValueError('Observer stopped or bounded capacity exhausted')
            if any(previous is event for previous in self.events):
                raise ValueError('Retain a distinct immutable event per ticket')
            self.events.append(event)
            self.rows.append(dict(metadata=copy.deepcopy(metadata), before_record_ns=before_record_ns,
                after_record_ns=after_record_ns, completion_lower_ns=before_record_ns,
                completion_upper_ns=None, query_count=0, maximum_query_gap_ns=0,
                last_query_before_ns=None, last_not_ready_before_ns=None, error=None))

    def _query(self, event, row):
        before = time.monotonic_ns()
        try:
            ready = event.query()
            after = time.monotonic_ns()
        except Exception as error:
            row['error'] = type(error).__name__+': '+str(error)
            return
        if row['last_query_before_ns'] is not None:
            row['maximum_query_gap_ns'] = max(row['maximum_query_gap_ns'],
                before-row['last_query_before_ns'])
        row['last_query_before_ns'] = before
        row['query_count'] += 1
        if ready:
            row['completion_upper_ns'] = after
        else:
            row['completion_lower_ns'] = before
            row['last_not_ready_before_ns'] = before

    def _poll(self):
        while not self.stopped.is_set():
            with self.lock:
                pending = [(event, row) for event, row in zip(self.events, self.rows)
                    if row['completion_upper_ns'] is None and row['error'] is None]
            for event, row in pending:
                self._query(event, row)
            self.stopped.wait(self.interval)

    def close(self, *, drain_seconds=0.5):
        if not 0 <= drain_seconds <= 1:
            raise ValueError('Bounded host-only drain required')
        deadline = time.monotonic()+drain_seconds
        while time.monotonic() < deadline:
            with self.lock:
                pending = any(row['completion_upper_ns'] is None and row['error'] is None for row in self.rows)
            if not pending:
                break
            self.stopped.wait(min(self.interval, max(0, deadline-time.monotonic())))
        self.stopped.set()
        self.thread.join(timeout=1)
        return dict(records=[dict(row) for row in self.rows], observer_stopped=not self.thread.is_alive(),
            interval_seconds=self.interval, device_timestamp_conversion=False, added_CUDA_fences=0,
            actual_GPU_semantics_qualified=False, loaded_overhead_qualified=False,
            unknown_records=sum(row['completion_upper_ns'] is None for row in self.rows))


if __name__ == '__main__':
    print('{"default_off":true,"GPU_calls":0,"framework_imports":0,"authority_calls":0}')
