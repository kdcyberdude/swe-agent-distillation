"""Original actual-event observer with bounded capacity for faster600s updates."""
import importlib.util
import inspect
from pathlib import Path
import textwrap

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('sft40_original_fine',HERE/'small_sft30_fine_observer.py')
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
query=base.base.query


def capacity(function,before,after):
    source=inspect.getsource(function)
    if source.count(before)!=1:raise ValueError('Unique observer capacity seam required')
    changed=source.replace(before,after,1)
    if changed.replace(after,before,1)!=source:raise ValueError('Capacity inverse failed')
    namespace=dict(function.__globals__)
    exec(compile(textwrap.dedent(changed),str(__file__)+':'+function.__name__,'exec'),namespace)
    return namespace[function.__name__]


query.frozen.Observer.__init__=capacity(query.frozen.Observer.__init__,
    'record_cap <= 4096','record_cap <= 8192')
query.core.CompletionObserver.__init__=capacity(query.core.CompletionObserver.__init__,
    'maximum_events <= 8192','maximum_events <= 16384')
query.POLICY={**query.POLICY,'record_cap':8192,'maximum_events':16384}
Observer=base.Observer



def active_snapshot(self):
    """Capacity/error checks need pending tickets; completed rows stay retained."""
    with self.poller.lock:
        active=getattr(self,'_active_watch',{})
        cursor=getattr(self,'_active_cursor',0)
        for event,row in zip(self.poller.events[cursor:],self.poller.rows[cursor:]):
            active[id(event)]=row
        self._active_cursor=len(self.poller.rows)
        self._active_watch={key:row for key,row in active.items()
            if row['completion_upper_ns'] is None or row['error'] is not None}
        return {key:dict(row) for key,row in self._active_watch.items()}


def poll_pending(self):
    """Query the same immutable event objects; avoid rescanning completed rows."""
    cursor=0
    active=[]
    while not self.stopped.is_set():
        with self.lock:
            active.extend(zip(self.events[cursor:],self.rows[cursor:]))
            cursor=len(self.rows)
        waiting=[]
        for event,row in active:
            if row['completion_upper_ns'] is None and row['error'] is None:
                self._query(event,row)
            if row['completion_upper_ns'] is None and row['error'] is None:
                waiting.append((event,row))
        active=waiting
        self.stopped.wait(self.interval)


query.Observer.active_snapshot=active_snapshot
query.Observer.begin=capacity(query.Observer.begin,'self.snapshot()','self.active_snapshot()')
query.Observer.publish=capacity(query.Observer.publish,'self.snapshot()','self.active_snapshot()')
query.core.CompletionObserver._poll=poll_pending
query.POLICY={**query.POLICY,'completed_event_bookkeeping':'Retain all immutable records; capacity scans and polling visit pending/error tickets only'}
