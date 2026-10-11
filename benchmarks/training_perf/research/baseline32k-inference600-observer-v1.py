"""Default-off native inference metadata/events and conservative600s FLOP readout.

Root supplies an already-owned CUDA interface, clocks, source pins, real request
caps and a streaming sink. No imports/launches of frameworks, GPUs or workloads.
Head usefulness requires a separately joined actual sampler/delivery commitment.
"""
import ast
import copy
import hashlib
import inspect
import json
import math
import time
from types import CodeType

BF16_TFLOPS = (209.5,209.5,165.2,165.2,165.2,209.5)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def pair_prefix(end, window=None):
    bound = end if window is None else min(end,window)
    return bound*(bound+1)//2 + (end-bound)*bound


def forward_geometry(projections, lora, attention, head_shape, *, source_ref, extra_linear=0):
    """Actual forward-only represented matrix shapes; no SFT backward divisor."""
    require(source_ref and projections and all(o>0 and i>0 for o,i in projections),
            'Pinned actual per-device forward projection metadata required')
    require(all(r>0 and i>0 and o>0 for r,i,o in lora), 'Actual LoRA shapes required')
    require(all(c>0 and (w is None or w>0) for c,w in attention), 'Actual attention geometry required')
    vocab,hidden = head_shape
    require(vocab>0 and hidden>0 and extra_linear>=0, 'Actual head/extra projection geometry required')
    return dict(linear=sum(2*o*i for o,i in projections)+sum(2*r*(i+o) for r,i,o in lora)+extra_linear,
        attention=[dict(coefficient=c,window=w) for c,w in attention],
        head_per_row=2*vocab*hidden,source_ref=source_ref)


def small_geometry(shape_report, *, source_ref):
    """Reuse earned35-layer/20-shared-KV/LoRA32 geometry, no model file read."""
    require(len(shape_report['layers'])==35 and shape_report['LoRA_rank']==32
        and shape_report['LoRA_projection_count']==50 and shape_report['window']==512,
        'Original earned small geometry required')
    return dict(linear=shape_report['body_linear_flops_per_query'],
        attention=[dict(coefficient=r['attention_flops_per_allowed_pair'],
            window=512 if r['kind']=='sliding_attention' else None) for r in shape_report['layers']],
        head_per_row=shape_report['full_vocabulary_head_flops_per_row'],source_ref=source_ref)


def body_flops(geometry, start, end):
    require(type(start) is int and type(end) is int and 0<=start<=end<=32768,
            'Represented uncached query positions required')
    return (end-start)*geometry['linear']+sum(r['coefficient']*(
        pair_prefix(end,r['window'])-pair_prefix(start,r['window'])) for r in geometry['attention'])


class Observer:
    def __init__(self, *, enabled=False, cuda=None, sink=None, gpu=None, policy_epoch=None,
                 stream_join_verified=False, clock=time.monotonic, slots=8):
        self.enabled, self.cuda, self.sink, self.gpu = enabled,cuda,sink,gpu
        self.epoch, self.joined, self.clock = policy_epoch,stream_join_verified,clock
        self.requests, self.latest, self.pending, self.free = {},None,[],[]
        self.serial, self.errors, self.closed, self.t0, self.utc = 0,[],False,None,None
        if enabled:
            require(cuda and callable(sink) and gpu in range(6) and policy_epoch,
                    'Explicit root-owned runtime binding required')
            require(type(slots) is int and 1<=slots<=64, 'At most128 event objects')
            self.free = [(cuda.Event(enable_timing=True),cuda.Event(enable_timing=True)) for _ in range(slots)]

    def register(self, request_id, *, prompt_tokens, granted_output, policy_epoch):
        require(self.enabled and isinstance(request_id,str) and 0<len(request_id)<=128
            and request_id not in self.requests and len(self.requests)<4096
            and type(prompt_tokens) is int and type(granted_output) is int
            and 0<prompt_tokens and 0<granted_output and prompt_tokens+granted_output<=32768
            and policy_epoch==self.epoch, 'Actual unique request/cap/epoch metadata required')
        self.requests[request_id] = (prompt_tokens,granted_output)

    def start_window(self, *, t0, t0_UTC):
        require(self.enabled and self.t0 is None and math.isfinite(t0) and t0_UTC
            and not self.pending,'One root-owned postwarmup600s barrier required')
        self.t0,self.utc = t0,t0_UTC

    def fault(self, exc):
        if len(self.errors)<8:
            self.errors.append(type(exc).__name__+': '+str(exc)[:160])

    def queries(self, ids, starts, counts):
        require(0<len(ids)<=64 and len(ids)==len(starts)==len(counts), 'Actual bounded row mapping required')
        rows = []
        for request_id,start,count in zip(ids,starts,counts):
            prompt,output = self.requests[request_id]
            start,count = int(start),int(count)
            require(0<=start<start+count<=prompt+output<=32768, 'Actual scheduled positions exceed request cap')
            rows.append(dict(request_id=request_id,epoch=self.epoch,start=start,end=start+count,
                prompt_tokens=prompt,phase='prefill' if start<prompt else 'decode'))
        return rows

    def begin(self, phase, metadata):
        if not self.enabled or self.closed or self.t0 is None:
            return None
        try:
            self.poll()
            now = self.clock()
            if now<self.t0 or now>=self.t0+600:
                return None
            require(self.serial<262144,'Bounded262144 records; cap exhaustion is incomplete')
            require(self.free, 'Event pool exhausted; measurement incomplete, no blocking sync')
            require(len(json.dumps(metadata))<=16384, 'Bounded CPU metadata record required')
            start,end = self.free.pop()
            self.serial += 1
            stream = self.cuda.current_stream()
            row = dict(record_id=f'{self.gpu}:{self.epoch}:{self.serial}',gpu=self.gpu,
                phase=phase,metadata=metadata,host_begin=now,host_submit_end=None,
                host_completed=None,cuda_ms=None,stream_join_verified=self.joined)
            start.record(stream)
            ticket = (start,end,row,stream)
            self.pending.append(ticket)
            return ticket
        except Exception as exc:
            self.fault(exc)
            return None

    def end(self, ticket):
        if ticket is not None:
            try:
                ticket[1].record(ticket[3])
                ticket[2]['host_submit_end'] = self.clock()
            except Exception as exc:
                self.fault(exc)

    def poll(self):
        """FIFO nonblocking retirement; host bracket is a conservative time bound."""
        while self.pending:
            start,end,row,_ = self.pending[0]
            if row['host_submit_end'] is None or not end.query():
                break
            row['host_completed'] = self.clock()
            row['cuda_ms'] = float(start.elapsed_time(end))
            self.sink(row)
            self.pending.pop(0)
            self.free.append((start,end))

    def close(self):
        try:
            self.poll()
        except Exception as exc:
            self.fault(exc)
        self.closed = True
        return dict(complete=not self.pending and not self.errors,pending=len(self.pending),
            errors=self.errors,event_objects=2*(len(self.pending)+len(self.free)),
            record_count=self.serial,t0_monotonic=self.t0,t0_UTC=self.utc,
            complete600_host_interval=self.t0 is not None and self.clock()>=self.t0+600,
            head_commit_join_required=True)

    def begin_body_small(self, runner, scheduler, counts):
        if not self.enabled:
            return None
        try:
            ids = list(runner.input_batch.req_ids)
            rows = self.queries(ids,list(runner.input_batch.num_computed_tokens_cpu[:len(ids)]),list(counts))
            require(all(int(scheduler.num_scheduled_tokens[r])==q['end']-q['start'] for r,q in zip(ids,rows)),
                    'Classic scheduler/input row mapping changed')
            known = not runner.cache_config.kv_sharing_fast_prefill and not scheduler.scheduled_spec_decode_tokens
            self.latest = dict(backend='classic',queries=rows,body_geometry_known=known)
            ticket = self.begin('body',copy.deepcopy(self.latest))
            self.latest['body_record_id'] = None if ticket is None else ticket[2]['record_id']
            return ticket
        except Exception as exc:
            self.fault(exc)
            self.latest = None
            return None

    def begin_body_large(self, runner, scheduler, batch, dummy_run):
        if not self.enabled or dummy_run:
            self.latest = None
            return None
        try:
            rows = self.queries(list(batch.req_ids),list(batch.num_computed_tokens_np),list(batch.num_scheduled_tokens))
            known = (batch.fast_prefill is None and batch.num_draft_tokens==0
                and not scheduler.scheduled_spec_decode_tokens
                and sum(q['end']-q['start'] for q in rows)==int(batch.num_tokens))
            self.latest = dict(backend='staged_v5',queries=rows,body_geometry_known=known,
                executed_tokens=int(batch.num_tokens),padded_tokens=int(batch.num_tokens_after_padding))
            ticket = self.begin('body',copy.deepcopy(self.latest))
            self.latest['body_record_id'] = None if ticket is None else ticket[2]['record_id']
            return ticket
        except Exception as exc:
            self.fault(exc)
            self.latest = None
            return None

    def begin_head(self, runner, hidden, batch=None, *, local=False):
        if not self.enabled or self.latest is None:
            return None
        # Tensor.shape is host metadata; never read head/logits/tokens to CPU.
        try:
            ids = [q['request_id'] for q in self.latest['queries']] if batch is None else list(batch.req_ids)
            return self.begin('head',dict(backend='classic' if batch is None else 'staged_v5',
                executed_rows=int(hidden.shape[0]),local_vocabulary=local,request_ids=ids,
                body_record_id=self.latest['body_record_id'],
                query_context=[q for q in self.latest['queries'] if q['request_id'] in ids],
                useful_rows=None,commitment_required=True))
        except Exception as exc:
            self.fault(exc)
            return None


def instrument_source(source, backend):
    """Return source for root's private runtime namespace; never edit/import it.

    Only existing forward/head calls receive observational brackets. Root must
    bind _inference600 explicitly and validate every participating native stream.
    """
    require(backend in ('classic','staged_v5') and '_i600_' not in source, 'Exact fresh backend source required')
    tree,lines = ast.parse(source),source.splitlines(keepends=True)
    cls = next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='GPUModelRunner')
    methods = {n.name:n for n in cls.body if isinstance(n,ast.FunctionDef)}
    additions = []
    def insert(line, indent, text):
        additions.append((line,indent+text+'\n'))
    body = methods['execute_model']
    if backend=='classic':
        node = next(n for n in ast.walk(body) if isinstance(n,ast.Assign)
            and isinstance(n.value,ast.Call) and isinstance(n.value.func,ast.Attribute)
            and n.value.func.attr=='_model_forward')
        indent = lines[node.lineno-1][:len(lines[node.lineno-1])-len(lines[node.lineno-1].lstrip())]
        insert(node.lineno-1,indent,'_i600_body = _inference600.begin_body_small(self, scheduler_output, num_scheduled_tokens_np)')
        insert(node.end_lineno,indent,'_inference600.end(_i600_body)')
        head_method = body
    else:
        before = source.index('        # Run model.\n')
        after = source.index('        self.kv_connector.finish_forward()\n',before)
        insert(source[:before].count('\n'),'        ','_i600_body = _inference600.begin_body_large(self, scheduler_output, input_batch, dummy_run)')
        insert(source[:after].count('\n')+1,'        ','_inference600.end(_i600_body)')
        head_method = methods['sample']
    heads = [n for n in ast.walk(head_method) if isinstance(n,ast.Assign)
        and isinstance(n.value,ast.Call) and isinstance(n.value.func,ast.Attribute)
        and n.value.func.attr in ('compute_logits','compute_logits_local')]
    require(len(heads)==2,'Exact native full/local/PP head branches required')
    for node in heads:
        indent = lines[node.lineno-1][:len(lines[node.lineno-1])-len(lines[node.lineno-1].lstrip())]
        batch = '' if backend=='classic' else ', input_batch'
        local = node.value.func.attr=='compute_logits_local'
        insert(node.lineno-1,indent,f'_i600_head = _inference600.begin_head(self, sample_hidden_states{batch}, local={local})')
        insert(node.end_lineno,indent,'_inference600.end(_i600_head)')
    for at,line in sorted(additions,reverse=True):
        lines.insert(at,line)
    candidate = ''.join(lines)
    ast.parse(candidate)
    inverse = ''.join(line for line in candidate.splitlines(keepends=True)
        if not line.lstrip().startswith(('_i600_','_inference600.end(')))
    require(inverse==source,'Whole source inverse failed')
    return candidate,dict(source_sha256=hashlib.sha256(source.encode()).hexdigest(),
        candidate_sha256=hashlib.sha256(candidate.encode()).hexdigest(),
        whole_source_inverse=True,body_brackets=1,head_branches=len(heads),backend=backend)


def bind_methods(runner_class, source, *, backend, observer, source_pin):
    """Root's explicit future private-runtime binding; originals restore exactly."""
    require(observer.enabled and source_pin['sha256']==hashlib.sha256(source.encode()).hexdigest(),
            'Explicit owned observer and exact native source pin required')
    candidate,proof = instrument_source(source,backend)
    tree = ast.parse(candidate)
    cls = next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='GPUModelRunner')
    names = ('execute_model',) if backend=='classic' else ('execute_model','sample')
    originals = {name:getattr(runner_class,name) for name in names}
    replacements = {}
    original_cls = next(n for n in ast.parse(source).body
        if isinstance(n,ast.ClassDef) and n.name=='GPUModelRunner')
    def same_body(a,b):
        fields = ('co_code','co_names','co_varnames','co_freevars','co_argcount',
                  'co_posonlyargcount','co_kwonlyargcount')
        return (all(getattr(a,k)==getattr(b,k) for k in fields)
            and len(a.co_consts)==len(b.co_consts) and all(
                same_body(x,y) if isinstance(x,CodeType) and isinstance(y,CodeType) else x==y
                for x,y in zip(a.co_consts,b.co_consts)))
    for name in names:
        node = next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name==name)
        native = inspect.unwrap(originals[name])
        require(not native.__code__.co_freevars and '_inference600' not in native.__globals__,
                'Native closure/previous instrumentation must remain intact')
        original_node = copy.deepcopy(next(n for n in original_cls.body
            if isinstance(n,ast.FunctionDef) and n.name==name))
        original_node.decorator_list = []
        native_scope = dict(native.__globals__)
        original_unit = ast.Module(body=[ast.ImportFrom(module='__future__',
            names=[ast.alias(name='annotations')],level=0),original_node],type_ignores=[])
        exec(compile(ast.fix_missing_locations(original_unit),source_pin['path'],'exec'),native_scope)
        require(same_body(native.__code__,native_scope[name].__code__),
                'Actual runtime method differs from pinned source; preserve CURRENT/capture wrappers')
        scope = dict(native.__globals__,_inference600=observer)
        unit = ast.Module(body=[ast.ImportFrom(module='__future__',
            names=[ast.alias(name='annotations')],level=0),node],type_ignores=[])
        exec(compile(ast.fix_missing_locations(unit),source_pin['path']+':inference600','exec'),scope)
        replacements[name] = scope[name]
    for name,value in replacements.items():
        setattr(runner_class,name,value)
    def restore():
        for name,value in originals.items():
            setattr(runner_class,name,value)
    return restore,proof


class MinuteFlops:
    def __init__(self, *, t0, t0_UTC, geometries, active_gpus, peaks=BF16_TFLOPS):
        require(math.isfinite(t0) and t0_UTC and len(peaks)==6 and all(p>0 for p in peaks)
            and active_gpus and set(active_gpus)<=set(range(6)), 'Shared600s clock and both allocation references required')
        self.t0,self.utc,self.geometry,self.active,self.peaks = t0,t0_UTC,geometries,set(active_gpus),peaks
        self.bins = [[[0,0,False] for _ in range(10)] for _ in range(6)]
        self.whole = [[0,0,False] for _ in range(6)]
        self.seen,self.serials,self.records,self.executed,self.excluded,self.unplaced = {},{},0,0,0,0

    def unique(self, key, start, end):
        require(len(self.seen)<4096 or key in self.seen,'Bounded4096 request readout')
        prior = self.seen.setdefault(key,[])
        pieces = [(start,end)]
        for left,right in prior:
            pieces = [(a,b) for x,y in pieces for a,b in ((x,min(y,left)),(max(x,right),y)) if a<b]
        merged = []
        for a,b in sorted(prior+[[start,end]]):
            if merged and a<=merged[-1][1]:
                merged[-1][1] = max(b,merged[-1][1])
            else:
                merged.append([a,b])
        require(len(merged)<=64,'Bounded request query interval map')
        self.seen[key] = merged
        return pieces

    def add(self, row, *, head_commit=None):
        gpu,meta = row['gpu'],row['metadata']
        require(gpu in self.active,'Actual compute allocation differs')
        geometry = self.geometry.get(gpu)
        useful,executed = 0,0
        if row['phase']=='body':
            if geometry is None or meta.get('body_geometry_known') is not True:
                useful = None
            else:
                for q in meta['queries']:
                    a,b = q['start'],q['end']
                    executed += body_flops(geometry,a,b)
                    useful += sum(body_flops(geometry,x,y) for x,y in
                        self.unique((gpu,q['epoch'],q['request_id']),a,b))
        elif row['phase']=='head':
            executed = 0 if geometry is None else meta['executed_rows']*geometry['head_per_row']
            if geometry is None or head_commit is None:
                useful = None
            else:
                require(head_commit['record_id']==row['record_id'] and head_commit['actual_committed'] is True
                    and type(head_commit['returned_rows']) is int
                    and 0<=head_commit['returned_rows']<=meta['executed_rows'], 'Exact actual head delivery join required')
                useful = head_commit['returned_rows']*geometry['head_per_row']
        else:
            require(row['phase'] in ('sampler','warmup','replay','dummy'),'Unknown work phase')
        self.add_work(row,useful_flops=useful,executed_flops=executed)

    def add_work(self, row, *, useful_flops, executed_flops=0):
        """Shared scalar boundary accounting for source-proven inference/SFT units.

        SFT adapters credit original FW/useful VJP once and send replay/padding0.
        Host fields are outer possible-time bounds in the same monotonic clock.
        """
        gpu,useful = row['gpu'],useful_flops
        require(gpu in self.active and (useful is None or type(useful) is int and useful>=0)
            and type(executed_flops) is int and executed_flops>=0,'Actual allocation/integer matrix work required')
        ordinal = int(row['record_id'].rsplit(':',1)[1])
        require(ordinal>self.serials.get(gpu,0),'FIFO unique actual observation records required')
        self.serials[gpu] = ordinal
        self.records += 1
        self.executed += executed_flops
        self.excluded += max(0,executed_flops-useful) if useful is not None else 0
        a,b,ms = row.get('host_begin'),row.get('host_completed'),row.get('cuda_ms')
        placed = (row.get('stream_join_verified') is True and isinstance(a,(int,float))
            and isinstance(b,(int,float)) and math.isfinite(a) and math.isfinite(b) and b>a
            and (row.get('time_bounds_verified') is True or isinstance(ms,(int,float))
                and math.isfinite(ms) and 0<=ms/1000<=b-a+1e-6))
        if not placed:
            self.unplaced += 1
        intervals = [(self.t0+60*k,self.t0+60*(k+1),self.bins[gpu][k]) for k in range(10)]
        intervals.append((self.t0,self.t0+600,self.whole[gpu]))
        for left,right,bounds in intervals:
            if placed and not (a<right and b>left):
                continue
            if useful is None:
                bounds[2] = True
            else:
                bounds[1] += useful
                if placed and left<=a and b<=right:
                    bounds[0] += useful

    def finish(self, *, observed_end, capture_complete, threshold_pct=25):
        complete = (capture_complete is True and isinstance(observed_end,(int,float))
            and math.isfinite(observed_end) and observed_end>=self.t0+600)
        def metric(bounds, peak, seconds):
            lower,upper,unknown = bounds
            return dict(useful_FLOPs_lower=lower,useful_FLOPs_upper=None if unknown else upper,
                MFU_pct=(100*lower/(peak*1e12*seconds) if complete and not unknown and lower==upper else None),
                MFU_lower_pct=100*lower/(peak*1e12*seconds),
                MFU_upper_pct=None if unknown else 100*upper/(peak*1e12*seconds))
        def aggregate(items):
            items = list(items)
            return [sum(r[0] for r in items),sum(r[1] for r in items),any(r[2] for r in items)]
        windows = []
        for index in range(10):
            total = aggregate(self.bins[g][index] for g in self.active)
            windows.append(dict(index=index,offset_seconds=[60*index,60*(index+1)],
                per_GPU=[metric(self.bins[g][index],self.peaks[g],60) for g in range(6)],
                active_allocation=metric(total,sum(self.peaks[g] for g in self.active),60),
                full_six_hardware=metric(total,sum(self.peaks),60)))
        total = aggregate(self.whole[g] for g in self.active)
        whole = dict(active_allocation=metric(total,sum(self.peaks[g] for g in self.active),600),
            full_six_hardware=metric(total,sum(self.peaks),600))
        return dict(schema='baseline32k_native_inference600_useful_matrix_bounds_v1',
            t0_monotonic=self.t0,t0_UTC=self.utc,whole_seconds=600,windows=windows,whole=whole,
            per_GPU_whole=[metric(r,self.peaks[g],600) for g,r in enumerate(self.whole)],
            compute_GPUs=sorted(self.active),reserved_GPUs=list(range(6)),
            nominal_precision_reference='Dense BF16-equivalent; other precision requires explicit peaks/cohort',
            nominal_peak_TFLOPS=list(self.peaks),full_six_peak_TFLOPS=sum(self.peaks),
            complete600_capture=complete,records=self.records,unplaced_records=self.unplaced,
            executed_known_matrix_FLOPs=self.executed,excluded_known_matrix_FLOPs=self.excluded,
            full_hardware_threshold_lower_bound_met=complete and self.records>0 and not self.unplaced
                and not total[2] and whole['full_six_hardware']['MFU_lower_pct']>=threshold_pct
                and all(w['full_six_hardware']['useful_FLOPs_upper'] is not None
                    and w['full_six_hardware']['MFU_lower_pct']>=threshold_pct for w in windows),
            qualified=False,all_six_bandwidth_power_energy=None,
            scope='Useful forward body and actual-delivered head matrix work only. Query cache/replay/padding excluded; no sampler/softmax/body expansion. All wall waits remain in600s and each60s denominator. Straddling dispatches give conservative bounds without uniform interpolation; stream/delivery/geometry gaps stay unknown. Counter/energy and quality joins still required.')


if __name__=='__main__':
    print('{"default_off":true,"GPU_framework_calls":0,"dispatch_allowed":false}')
