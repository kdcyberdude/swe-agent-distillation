"""Same retained CUDA witnesses; constant-time submission and pending-only collection."""
import importlib.util,inspect,textwrap
from pathlib import Path
p=Path(__file__).with_name('small_sft40_fine_observer_v2.py')
s=importlib.util.spec_from_file_location('sft50_observer_parent',p);base=importlib.util.module_from_spec(s);s.loader.exec_module(base)
query=base.query


def transform(function,seams):
    source=textwrap.dedent(inspect.getsource(function));changed=source
    for before,after in seams:
        assert changed.count(before)==1;changed=changed.replace(before,after,1)
    inverse=changed
    for before,after in reversed(seams):inverse=inverse.replace(after,before,1)
    assert inverse==source
    namespace=dict(function.__globals__);exec(compile(changed,__file__+':'+function.__name__,'exec'),namespace)
    return namespace[function.__name__]


query.core.CompletionObserver.submit=transform(query.core.CompletionObserver.submit,[
    ('        if any(previous is event for previous in self.events):',
     "        if not hasattr(self, '_submitted_rows'):\n            self._submitted_rows={id(e):r for e,r in zip(self.events,self.rows)}\n        if id(event) in self._submitted_rows:"),
    ('            last_query_before_ns=None, last_not_ready_before_ns=None, error=None))',
     "            last_query_before_ns=None, last_not_ready_before_ns=None, error=None))\n        self._submitted_rows[id(event)]=self.rows[-1]")])


def pending_snapshot(self):
    with self.poller.lock:
        index=getattr(self.poller,'_submitted_rows',{})
        wanted={id(ticket[name]) for ticket in self.pending for name in ('first_proxy','last_proxy') if ticket[name] is not None}
        return {key:dict(index[key]) for key in wanted if key in index}
query.Observer.pending_snapshot=pending_snapshot

original_publish=query.Observer.publish

def publish(self,ticket,event,marker,before,after):
    handle=int(event.cuda_event)
    if not hasattr(self,'_published_handles'):
        self._published_handles=[];self._published_handle_set=set()
    if handle in self._published_handle_set:
        self.disable_capture('event_handle_reuse',missing_unit=True);return
    self._published_handle_set.add(handle);self._published_handles.append(handle)
    return original_publish(self,ticket,event,marker,before,after)
query.Observer.publish=publish

# Preserve the immutable history; only the lookup and repeated validation change.
source='''    snapshot=self.snapshot();waiting=[]
    handles=[int(event.cuda_event) for event in self.event_refs if event.cuda_event]
    if len(handles)!=len(set(handles)):
        self.disable_capture('event_handle_reuse',missing_unit=True)
'''
query.Observer.collect=transform(query.Observer.collect,[(source,'    snapshot=self.pending_snapshot();waiting=[]\n')])
original_close=query.Observer.close

def close(self,*,failed=False):
    if not self.closed:
        handles=[int(event.cuda_event) for event in self.event_refs]
        if handles!=getattr(self,'_published_handles',[]) or len(handles)!=len(set(handles)):
            self.disable_capture('event_handle_reuse_or_change',missing_unit=True)
    return original_close(self,failed=failed)
query.Observer.close=close
query.POLICY={**query.POLICY,'completed_event_bookkeeping':'All immutable events/query rows retained; indexed submit/pending collection, incremental handle uniqueness plus complete final handle validation'}
Observer=base.Observer
