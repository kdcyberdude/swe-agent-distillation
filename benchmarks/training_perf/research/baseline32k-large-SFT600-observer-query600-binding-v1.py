"""Default-off fresh-event host envelopes on the frozen native SFT unit scopes."""
import importlib.util
from pathlib import Path
import time

HERE = Path(__file__).resolve().parent
def load(name,filename):
    spec=importlib.util.spec_from_file_location(name,HERE/filename)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
frozen=load('query600_frozen_useful_scopes','baseline32k-SFT600-observer-v1.py')
core=load('query600_root_completion_core','baseline32k-event-completion-observer-v1.py')
POLICY=dict(interval_seconds=.001,maximum_events=4096,maximum_active_events=64,
    record_cap=2048,event_cap=512,query_witness_storage='bounded first/last/count/gap scalars',
    clock='CLOCK_MONOTONIC nanoseconds; NOT_READY before/SUCCESS after',
    stream_scope='Same pinned current stream for each counted original unit; no inferred whole-device timestamp',
    no_re_record_or_recycle=True,retain_handles_until_worker_cleanup=True,
    capture_failure='disable further capture; explicit unknown gap; native work continues',
    additional_CUDA_fences=0,additional_tensor_copies=0,replay_useful_flops=0,
    loaded_all6_overhead_qualified=False,full600_qualified=False)
OWNED_UNSTOPPED=[]


class QueryWitness:
    def __init__(self,event):
        self.event=event;self.first_before_ns=None;self.last_before_ns=None;self.last_after_ns=None
        self.maximum_gap_ns=0;self.count=0;self.not_ready_count=0;self.error=None
    @property
    def cuda_event(self):return self.event.cuda_event
    def query(self):
        before=time.monotonic_ns()
        try:ready=self.event.query()
        except Exception as error:
            self.error=type(error).__name__+': '+str(error);raise
        after=time.monotonic_ns()
        if self.first_before_ns is None:self.first_before_ns=before
        if self.last_before_ns is not None:self.maximum_gap_ns=max(self.maximum_gap_ns,before-self.last_before_ns)
        self.last_before_ns=before;self.last_after_ns=after;self.count+=1;self.not_ready_count+=int(not ready)
        return ready
    def receipt(self):
        return dict(first_query_before_ns=self.first_before_ns,last_query_before_ns=self.last_before_ns,
            last_query_after_ns=self.last_after_ns,maximum_query_gap_ns=self.maximum_gap_ns,
            query_count=self.count,not_ready_count=self.not_ready_count,error=self.error)


class Observer(frozen.Observer):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.event_refs=[];self.query_tickets=[];self.poller=None;self.poller_stopped=False
        try:
            self.poller=core.CompletionObserver(enabled=True,interval_seconds=POLICY['interval_seconds'],
                maximum_events=POLICY['maximum_events'])
        except Exception as error:self.disable_capture('poller_setup: '+type(error).__name__+': '+str(error))

    def snapshot(self):
        if self.poller is None:return {}
        with self.poller.lock:
            return {id(event):dict(row) for event,row in zip(self.poller.events,self.poller.rows)}

    def begin(self,unit,phase,useful_flops):
        if self.update==0:return None
        # Entry guard closes the observer-first/control-next latent probe branch.
        if self.capture_disabled or self.closed or self.poller is None or self.poller.stopped.is_set():
            self.disable_capture('capture_unavailable',missing_unit=True);return None
        snapshot=self.snapshot()
        if any(row['error'] for row in snapshot.values()):
            self.disable_capture('actual_event_query_error',missing_unit=True);return None
        active=sum(row['completion_upper_ns'] is None and row['error'] is None for row in snapshot.values())
        if active>=POLICY['maximum_active_events']-1 or len(self.event_refs)+2>POLICY['maximum_events'] \
                or len(self.pending)>=self.event_cap or len(self.rows)+len(self.pending)>=self.record_cap-1:
            self.disable_capture('bounded_event_or_record_capacity',missing_unit=True);return None
        frozen.require(useful_flops is None or type(useful_flops) is int and useful_flops>=0,'Original useful scalar scope')
        self.ordinal+=1
        row=dict(record_id=f'{self.rank}:{self.common_start_ns}:{self.ordinal}',rank=self.rank,gpu=self.rank,
            gpu_UUID=self.UUIDs[self.rank],update=self.update,unit=unit,phase=phase,useful_flops=useful_flops,
            start_ns_min=self.clock(),start_ns_max=None,end_ns_min=None,end_ns_max=None,
            completed=False,stream_join_verified=False,time_bounds_verified=False,status='awaiting_actual_event_queries')
        ticket=dict(row=row,first=None,last=None,first_proxy=None,last_proxy=None,stream=None)
        self.pending.append(ticket);self.query_tickets.append(ticket)
        try:
            stream=self.torch.cuda.current_stream();event=self.torch.cuda.Event(enable_timing=True)
            self.event_refs.append(event)
            before=self.clock();event.record(stream);after=self.clock()
            ticket.update(first=event,stream=int(stream.cuda_stream))
            self.publish(ticket,event,'first',before,after)
        except Exception as error:
            row['capture_error']=type(error).__name__+': '+str(error)
            self.disable_capture('event_begin_failed',missing_unit=True)
        return ticket

    def publish(self,ticket,event,marker,before,after):
        if sum(row['completion_upper_ns'] is None and row['error'] is None for row in self.snapshot().values())>=POLICY['maximum_active_events']:
            self.disable_capture('bounded_active_query_capacity',missing_unit=True);return
        proxy=QueryWitness(event);ticket[marker+'_proxy']=proxy
        self.poller.submit(proxy,before_record_ns=before,after_record_ns=after,
            metadata=dict(record_id=ticket['row']['record_id'],marker=marker,gpu=self.rank,
                gpu_UUID=self.UUIDs[self.rank],handle=int(event.cuda_event),stream=ticket['stream'],generation=1))

    def end(self,ticket):
        if ticket is None:return
        if self.capture_disabled or self.closed or self.poller is None or self.poller.stopped.is_set():return
        if ticket['last'] is not None:
            self.disable_capture('duplicate_event_end',missing_unit=True);return
        try:
            stream=self.torch.cuda.current_stream();event=self.torch.cuda.Event(enable_timing=True)
            self.event_refs.append(event)
            before=self.clock();event.record(stream);after=self.clock();ticket['last']=event
            if int(stream.cuda_stream)!=ticket['stream']:
                self.disable_capture('actual_unit_stream_changed',missing_unit=True);return
            self.publish(ticket,event,'last',before,after)
        except Exception as error:
            ticket['row']['capture_error']=type(error).__name__+': '+str(error)
            self.disable_capture('event_end_failed',missing_unit=True)

    def collect(self):
        snapshot=self.snapshot();waiting=[]
        handles=[int(event.cuda_event) for event in self.event_refs if event.cuda_event]
        if len(handles)!=len(set(handles)):
            self.disable_capture('event_handle_reuse',missing_unit=True)
        for ticket in self.pending:
            a=snapshot.get(id(ticket['first_proxy']));b=snapshot.get(id(ticket['last_proxy']))
            if not a or not b or a['completion_upper_ns'] is None or b['completion_upper_ns'] is None:
                waiting.append(ticket);continue
            row=ticket['row']
            lower,upper=a['completion_lower_ns'],b['completion_upper_ns']
            valid=not a['error'] and not b['error'] and 0<lower<=a['completion_upper_ns'] \
                and 0<b['completion_lower_ns']<=upper and lower<=upper \
                and a['metadata']['stream']==b['metadata']['stream']==ticket['stream']
            if not valid:
                self.disable_capture('event_completion_order_or_query_error',missing_unit=True)
                waiting.append(ticket);continue
            row.update(start_ns_min=lower,start_ns_max=a['completion_upper_ns'],
                end_ns_min=b['completion_lower_ns'],end_ns_max=upper,completed=True,
                stream_join_verified=True,time_bounds_verified=True,status='complete_actual_query_envelopes',
                start_query=ticket['first_proxy'].receipt(),end_query=ticket['last_proxy'].receipt(),
                start_record_bracket=[a['before_record_ns'],a['after_record_ns']],
                end_record_bracket=[b['before_record_ns'],b['after_record_ns']],
                event_handles=[a['metadata']['handle'],b['metadata']['handle']],stream=ticket['stream'],
                timing_scope='Last NOT_READY query-before or record-before through first SUCCESS query-after; no clock fit')
            self.rows.append(row)
        self.pending=waiting

    def synchronize(self,original):
        result=original()  # Exactly the original joined device fence, once.
        if self.update>0:
            self.observed_end_ns=self.clock()
            try:self.collect()
            except Exception as error:self.disable_capture('metadata_collect: '+type(error).__name__+': '+str(error))
        return result

    def close(self,*,failed=False):
        if self.closed:return
        try:
            if self.poller is not None:
                capture=self.poller.close(drain_seconds=.5);self.poller_stopped=capture['observer_stopped']
                if not self.poller_stopped:
                    OWNED_UNSTOPPED.append(self)
                    self.disable_capture('query_thread_not_stopped')
            self.collect()
            if self.pending:self.disable_capture('missing_or_unqueried_completion')
        except Exception as error:self.disable_capture('observer_close: '+type(error).__name__+': '+str(error))
        finally:super().close(failed=failed)

    def receipt(self):
        value=super().receipt()
        value.update(query_policy=POLICY,query_thread_stopped=self.poller_stopped,
            retained_event_count=len(self.event_refs),query_count=sum(
                proxy.count for ticket in self.query_tickets for proxy in (ticket['first_proxy'],ticket['last_proxy']) if proxy),
            actual_event_completion_bounds=True,device_timestamp_conversion=False,
            capture_complete=value['capture_complete'] and self.poller_stopped,
            under_training_clock_qualified=False,loaded_all6_overhead_qualified=False)
        return value


if __name__=='__main__':
    print('{"default_off":true,"framework_imports":0,"GPU_calls":0,"authority_calls":0}')
