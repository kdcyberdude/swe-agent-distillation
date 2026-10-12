"""Held bounded local-attention graph successor with original native fallback."""
import hashlib, importlib.util, time
from pathlib import Path
H=Path(__file__).resolve().parent
OP=H/'sft31-astra-current-attention-graph-resume-20261011-candidate-v1.py'
OP_SHA='fc013b60886c726b3fff288e92daf12027f9cf1f70fcc0b01fe1b313c219c5cb'
LENGTHS=((1924,1812,1877,1952,1950,1935),(1847,1665,1789,1934,1851,1749),
 (1524,1494,1581,1784,1617,1600),(1434,1423,1530,1506,1581,1506),
 (1225,1294,1308,1303,1482,1253),(1627,1524,1696,1933,1786,1614))

def require(ok,message):
    if not ok:raise ValueError(message)

def attach(owner, *, rank, boundary, phases=('forward','vjp'), root_admitted=False):
    """boundary(phase,key) must be a reviewed all-rank capture-quiescence context.

    Its implementation is intentionally required from the coordinated training
    route; a no-op boundary is not admissible. Costs remain inside caller timing.
    """
    require(root_admitted is True,'Operation, boundary and training fit require separate root admission')
    require(rank in range(6) and callable(boundary),'Exact rank and explicit coordinated preparation boundary')
    require(phases in (('forward',),('vjp',),('forward','vjp')),'Pinned phase subset from operation evidence')
    require(owner.active is None and not owner.closed,'Attach only at quiescent Owner setup')
    require(hashlib.sha256(OP.read_bytes()).hexdigest()==OP_SHA,'Immutable operation scheduling implementation')
    spec=importlib.util.spec_from_file_location('private_training_attention_graph',OP)
    op=importlib.util.module_from_spec(spec);spec.loader.exec_module(op)
    whole_cap=(30 if rank in (0,1,5) else 22)*2**30
    extra_cap=(3 if rank in (0,1,5) else 2)*2**30
    lengths=frozenset(LENGTHS[rank]);op.GRAPH_CAP=len(lengths)*len(phases);op.GPU_BYTES_CAP=whole_cap

    class TrainingSchedule(op.Schedule):
        def __init__(self):
            super().__init__(owner.torch,owner.core)
            self.training_preparation=[];self.graph_bytes={};self.native_fallbacks={'forward':0,'vjp':0}
        def invoke(self,phase,inputs,window):
            require(not self.closed and not self.failed and not self.busy,'Live serial training graph/core')
            self.native.validate(*inputs,window=window)
            require(inputs[0].shape[2] in lengths,'Original selected per-rank six-batch length inventory')
            if window is None or phase not in phases:
                self.native_fallbacks[phase]+=1
                return getattr(self.native,phase)(*inputs,window)
            require(window==1024,'Only original local1024 graph geometry')
            t=inputs[0].shape[2]
            expected=((1,32,t,256),(1,16,t,256),(1,16,t,256),(1,t,32,256))
            strides=((8192*t,256,8192,1),(4096*t,256,4096,1),(4096*t,256,4096,1),(8192*t,8192,256,1))
            require(all(tuple(x.shape)==s and tuple(x.stride())==r for x,s,r in zip(inputs,expected,strides)),
                    'Source-derived exact local layout must join runtime witness; no layout coercion')
            key=self.key(phase,inputs,window)
            if key not in self.entries:
                began=time.perf_counter()
                # Called from the existing productive Owner region. No optimizer,
                # model forward, corpus reorder or training-state prewarm occurs.
                with boundary(phase,key):
                    self.torch.cuda.synchronize(inputs[0].device)
                    require(self.torch.cuda.memory_reserved(inputs[0].device)<=whole_cap,'Unchanged whole-device cap before capture')
                    try:
                        record=self.prepare(phase,inputs,window)
                        entry=self.entries[key]
                        pool=tuple(entry['graph'].pool())
                        segments=self.torch.cuda.memory_snapshot(mempool_id=pool,include_traces=False)
                        require(segments and all(tuple(s['segment_pool_id'])==pool for s in segments),'Private graph pool accounting without raw traces')
                        # Static operands are allocated outside the graph pool;
                        # graph outputs, scratch and cached pool blocks are inside.
                        static=sum(x.untyped_storage().nbytes() for x in entry['inputs'])
                        self.graph_bytes[key]=static+sum(s['total_size'] for s in segments)
                        require(sum(self.graph_bytes.values())<=extra_cap,'Explicit extra graph/static residency cap')
                        require(self.torch.cuda.memory_reserved(inputs[0].device)<=whole_cap,'Unchanged whole-device cap after capture')
                        self.training_preparation.append(dict(phase=phase,T=t,graph_resident_bytes=self.graph_bytes[key],
                            total_extra_graph_resident_bytes=sum(self.graph_bytes.values()),extra_cap_bytes=extra_cap,
                            whole_cap_bytes=whole_cap,seconds=time.perf_counter()-began,
                            productive_ledger_delta=record['productive_ledger_delta']))
                    except BaseException:
                        self.failed=True
                        raise
                self.training_preparation[-1]['seconds']=time.perf_counter()-began
            return super().invoke(phase,inputs,window)
    schedule=TrainingSchedule();owner.core=schedule
    return schedule
