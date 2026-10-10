"""Default-off retained global graph owner; supplied Torch, unchanged arithmetic."""
from contextlib import contextmanager
import os
import time

FULL_LEDGER = dict(forward_mm=24, backward_mm=288, FP32_output_mm=312,
    BF16_input_mm=312, analytic_one_key_rows=32, KV_group_adds=112, outer_KV_adds=16)
EXPECTED_LEDGER = {k: 3*v for k,v in FULL_LEDGER.items()}

def require(ok, message):
    if not ok:
        raise ValueError(message)

class GraphOwner:
    def __init__(self, torch, core, flags, restore_flags, inputs, *, enabled=False):
        require(enabled, "Graph operation explicitly admitted")
        require(os.environ.get('CUBLAS_WORKSPACE_CONFIG') == ':4096:8'
            and flags(torch) == [False]*5, "Pre-CUDA workspace and external False5")
        self.torch, self.core = torch, core
        self.flags, self.restore_flags = flags, restore_flags
        self.inputs = inputs
        self.stream = torch.cuda.Stream()
        self.graphs, self.outputs, self.static = {}, {}, {}
        self.secondary_errors, self.phase_reports = [], []
        self.phase_counts = dict(warm_forward=0,warm_backward=0,capture_forward=0,
            capture_backward=0,eager_forward=0,eager_backward=0,replay_forward=0,replay_backward=0)
        self.restored = 0
        self.setup_done = self.closed = False
        self.close_report = None
        self.copy_lengths_bytes = 0
        self.last_event = None
        self.graph_api = dict(captures=0,replays=0,resets=0)
        self.fill_policy = torch.utils.deterministic.fill_uninitialized_memory
        require(self.fill_policy is True, "Current fill policy unchanged; EF excluded")
        q,k,v,go = [inputs[n] for n in ('Q','K','V','gO')]
        require(tuple(q.shape)==(1,32,1924,512) and tuple(k.shape)==tuple(v.shape)==(1,4,1924,512)
            and tuple(go.shape)==(1,1924,32,512), "Retained global geometry")
        core.validate(q,k,v,go,window=None)
        self.contract = {n: (tuple(x.shape),tuple(x.stride()),x.dtype,x.device) for n,x in inputs.items()}
        for n,x in inputs.items():
            self.static[n] = torch.empty_strided(x.shape,x.stride(),dtype=x.dtype,device=x.device)
            require(tuple(self.static[n].stride())==tuple(x.stride()), "Exact static strides")

    @contextmanager
    def phase(self, name):
        require(not self.closed and name in self.phase_counts and self.phase_counts[name]==0
            and self.flags(self.torch)==[False]*5, "Single owned phase and strict external flags")
        primary = None
        try:
            self.torch.use_deterministic_algorithms(True,warn_only=False)
            m=self.torch.backends.cuda.matmul
            m.allow_tf32=m.allow_bf16_reduced_precision_reduction=m.allow_fp16_reduced_precision_reduction=False
            require(self.flags(self.torch)==[True,False,False,False,False], "Strict captured/eager flags")
            yield
            require(self.flags(self.torch)==[True,False,False,False,False]
                and self.torch.utils.deterministic.fill_uninitialized_memory is self.fill_policy,
                "Immutable flags/fill policy")
            self.phase_counts[name]+=1
        except BaseException as error:
            primary=error
            raise
        finally:
            errors=self.restore_flags(self.torch,[False]*5)
            self.secondary_errors.extend(dict(stage=name,**e) for e in errors)
            restored=not errors and self.flags(self.torch)==[False]*5
            self.restored+=int(restored)
            if not restored and primary is None:
                raise RuntimeError("Graph phase flag restoration failed")

    def input_copy(self, backward):
        names=('Q','K','V','gO') if backward else ('Q','K','V')
        for n in names:
            x=self.inputs[n]
            require((tuple(x.shape),tuple(x.stride()),x.dtype,x.device)==self.contract[n], "Unchanged replay input contract")
            self.static[n].copy_(x)
            self.copy_lengths_bytes+=x.numel()*x.element_size()

    def call(self, backward):
        q,k,v=[self.static[n] for n in ('Q','K','V')]
        return self.core.vjp(q,k,v,self.static['gO'],None) if backward else (self.core.forward(q,k,v,None),)

    def setup(self):
        require(not self.setup_done and not self.closed, "One graph setup")
        started=time.monotonic()
        producer=self.torch.cuda.current_stream()
        self.stream.wait_stream(producer)
        with self.torch.no_grad(), self.torch.cuda.stream(self.stream):
            self.input_copy(True)
            for backward,label in ((False,'forward'),(True,'backward')):
                with self.phase('warm_'+label):
                    result=self.call(backward)
                del result
            self.stream.synchronize()
            for backward,label in ((False,'forward'),(True,'backward')):
                graph=self.torch.cuda.CUDAGraph()
                # Separate private pools; torch.cuda.graph includes documented setup sync/cache clearing.
                self.graphs[label]=graph
                with self.phase('capture_'+label):
                    with self.torch.cuda.graph(graph,stream=self.stream,capture_error_mode='global'):
                        self.outputs[label]=self.call(backward)
                self.graph_api['captures']+=1
            self.stream.synchronize()
        producer.wait_stream(self.stream)
        require(self.core.ledger=={k:2*v for k,v in FULL_LEDGER.items()}, "Two ordinary setup core calls, no replay ledger")
        self.setup_done=True
        return dict(host_seconds=time.monotonic()-started, ordinary_core_complete_operations=2,
            capture_API_calls=2,graph_replay_API_calls=0,Python_mm_ledger=dict(self.core.ledger),
            hidden_capture_sync_and_cache_clearing_counted=True, independent_graph_pools=True)

    def operation(self, *, replay=False):
        require(self.setup_done and not self.closed, "Setup before owned operation")
        began=time.monotonic()
        producer=self.torch.cuda.current_stream()
        self.stream.wait_stream(producer)
        owned,events={},[]
        before=dict(self.core.ledger)
        copies_before=self.copy_lengths_bytes
        kind='replay' if replay else 'eager'
        with self.torch.no_grad(),self.torch.cuda.stream(self.stream):
            for backward,label,names in ((False,'forward',('Y',)),(True,'backward',('gQ','gK','gV'))):
                marks=[self.torch.cuda.Event(enable_timing=True) for _ in range(4)]
                with self.phase(kind+'_'+label):
                    with self.torch.profiler.record_function('graph_'+kind+'_'+label+'_total'):
                        marks[0].record(self.stream)
                        with self.torch.profiler.record_function('graph_'+kind+'_'+label+'_input_copy'):
                            self.input_copy(backward)
                        marks[1].record(self.stream)
                        with self.torch.profiler.record_function('graph_'+kind+'_'+label+'_compute'):
                            if replay:
                                self.graphs[label].replay()
                                self.graph_api['replays']+=1
                                result=self.outputs[label]
                            else:
                                result=self.call(backward)
                        marks[2].record(self.stream)
                        with self.torch.profiler.record_function('graph_'+kind+'_'+label+'_owned_output_copy'):
                            for n,value in zip(names,result):
                                owned[n]=value.clone()
                                require(owned[n].data_ptr()!=value.data_ptr(), "Owned outputs never borrow graph storage")
                                self.copy_lengths_bytes+=value.numel()*value.element_size()
                        marks[3].record(self.stream)
                        self.last_event=marks[3]
                events.append((label,marks))
                del result
        self.last_event.synchronize()
        producer.wait_event(self.last_event)
        if replay:
            require(self.core.ledger==before==EXPECTED_LEDGER, "Replay does not execute/inflate Python mm ledger")
        else:
            require(self.core.ledger==EXPECTED_LEDGER, "Three ordinary complete core operations including control")
        timing={label:dict(input_copy_seconds=m[0].elapsed_time(m[1])/1000,
            compute_or_replay_seconds=m[1].elapsed_time(m[2])/1000,
            owned_output_copy_seconds=m[2].elapsed_time(m[3])/1000,
            total_seconds=m[0].elapsed_time(m[3])/1000) for label,m in events}
        report=dict(kind=kind,host_seconds=time.monotonic()-began,CUDA_event_seconds=timing,
            copied_tensor_lengths_bytes=self.copy_lengths_bytes-copies_before,
            Python_mm_ledger_before=before,Python_mm_ledger_after=dict(self.core.ledger),
            graph_replay_API_calls=2 if replay else 0,owned_output_copies=True,
            producer_replay_copy_consumer_event_join=True,graph_kernel_replay_count=None)
        require(report['copied_tensor_lengths_bytes']==362512384, "Mandatory FW/BW input and four output copies")
        self.phase_reports.append(report)
        return owned,report

    def close(self, *, complete=False, primary=None):
        if self.closed:
            return self.close_report
        self.closed=True
        errors=[]
        joined=False
        try:
            self.stream.synchronize()
            joined=True
        except BaseException as error:
            errors.append(dict(stage='stream_join',type=type(error).__name__,message=str(error)))
        reset_failed=False
        # Failed join leaves consumers unknown: do not reset or release their storage.
        if joined:
            for label,graph in list(self.graphs.items()):
                try:
                    graph.reset()
                    self.graph_api['resets']+=1
                except BaseException as error:
                    reset_failed=True
                    errors.append(dict(stage=label+'_graph_reset',type=type(error).__name__,message=str(error)))
        released=joined and not reset_failed
        if released:
            self.graphs.clear(); self.outputs.clear(); self.static.clear(); self.inputs.clear()
            self.last_event=None
        errors.extend(dict(stage='close_flags',**e) for e in self.restore_flags(self.torch,[False]*5))
        self.secondary_errors.extend(errors)
        report=dict(phase_counts=dict(self.phase_counts),regions_restored=self.restored,
            graph_API_calls=dict(self.graph_api),Python_mm_ledger=dict(self.core.ledger),
            secondary_errors=list(self.secondary_errors),flags_final=self.flags(self.torch),
            fill_policy_unchanged=self.torch.utils.deterministic.fill_uninitialized_memory is self.fill_policy,
            closed=True,graphs_and_static_outputs_released=released,
            stream_join_completed=joined,retained_on_failed_join=not joined,
            retained_on_failed_reset=reset_failed,graph_repeatability_qualified=False)
        self.close_report=report
        if complete:
            require(all(v==1 for v in self.phase_counts.values()) and self.restored==8
                and self.graph_api==dict(captures=2,replays=2,resets=2)
                and self.core.ledger==EXPECTED_LEDGER and not self.secondary_errors
                and report['flags_final']==[False]*5 and report['fill_policy_unchanged'] and released,
                "Actual setup/eager/replay/cleanup accounting")
        if errors and primary is None:
            raise RuntimeError("Graph cleanup failed")
        return report
