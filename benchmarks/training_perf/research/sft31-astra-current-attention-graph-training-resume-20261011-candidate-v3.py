"""Held coordinated local attention capture at every rank's layer0 FW boundary."""
import ast, hashlib, inspect, textwrap, time
from datetime import timedelta
from pathlib import Path
from types import ModuleType, MethodType
H=Path(__file__).resolve().parent
V2=H/'sft31-astra-current-attention-graph-training-resume-20261011-candidate-v2.py'
CONFIG=H.parents[2]/'models/gemma-4-31b-it-qat-w4a16-ct/config.json'
V2_SHA='86294cb8a98c3f595bffd2b64a32910412b4b939e6f0835c8a6ffe00cdc19af2'
CONFIG_SHA='b100d85e571c25b688e82919d819253063a1defb0e6cee3b9b1c1fbad99bd0c2'

def require(ok,message):
    if not ok:raise ValueError(message)

def successor():
    source=V2.read_text()
    require(hashlib.sha256(source.encode()).hexdigest()==V2_SHA,'Frozen bounded local training successor')
    begin=source.index('            if key not in self.entries:')
    end=source.index('            return super().invoke',begin)
    old=source[begin:end]
    new="            require(key in self.entries,'Only coordinated layer0 preparation; no conditional collective/capture')\n"
    changed=source[:begin]+new+source[end:]
    require(changed.replace(new,old,1)==source,'Entire successor inverse except relocation of preparation')
    ast.parse(changed)
    module=ModuleType('private_coordinated_training_graph');module.__file__=str(V2)
    exec(compile(changed,str(V2)+':coordinated_preparation_inverse','exec'),vars(module))
    return module,source,changed

class Coordinator:
    def __init__(self,owner,protocol,store,run_key,phases):
        self.owner,self.protocol,self.store=owner,protocol,store
        self.raw=protocol.owner;self.rank=owner.rank;self.torch=owner.torch;self.dist=protocol.dist
        require(self.rank==self.raw.rank and self.raw.group is not None,'Existing rank/private raw NCCL group')
        require(isinstance(run_key,str) and 1<=len(run_key)<=128 and run_key.isascii(),'Unique admitted run prefix')
        self.prefix=run_key+'/attention-capture-v3';self.phases=phases;self.records=[];self.seen=[]
        self.barrier_calls=0;self.raw_work_waits=0;self.ready_waits=0;self.consumer_waits=0
        self.schedule=None;self.restore=[];self.failed=False
    def host_join(self,step,stage):
        prefix=f'{self.prefix}/{step}/{stage}/'
        self.store.set(prefix+str(self.rank),'1')
        self.store.wait([prefix+str(rank) for rank in range(6)],timedelta(seconds=120))
    def drain(self):
        raw=self.raw
        require(not raw.retention_required and raw.current_layer==0 and raw.phase=='forward','Healthy original layer0 current raw views')
        before=[(slot['state'],slot['key'],id(slot['buffer']),id(slot['output']),id(slot['input']),id(slot['work'])) for slot in raw.slots]
        # Join retained Work without clearing, retiring or changing slot ownership.
        for slot in raw.slots:
            if slot['work'] is not None:
                require(slot['work'].wait() is not False,'Complete retained raw prefetch Work')
                self.raw_work_waits+=1
            if slot['ready'] is not None:
                slot['ready'].synchronize();self.ready_waits+=1
        raw.prefetch_stream.synchronize()
        self.protocol.drain_FSDP()  # Existing all61 state Work joins and device sync.
        require(self.protocol.comm_streams is not None and len(self.protocol.comm_streams)==4,'Verified current four FSDP streams')
        for stream in (*self.protocol.comm_streams,*raw.used_streams):
            stream.synchronize();self.consumer_waits+=1
        self.torch.cuda.synchronize(raw.device)
        after=[(slot['state'],slot['key'],id(slot['buffer']),id(slot['output']),id(slot['input']),id(slot['work'])) for slot in raw.slots]
        require(before==after,'Waiting preserves current/prefetched buffers, Work and slot lifetime')
    def prepare(self,phase,inputs):
        s=self.schedule;key=s.key(phase,inputs,1024)
        if key in s.entries:return False
        s.prepare(phase,inputs,1024)
        entry=s.entries[key];pool=tuple(entry['graph'].pool())
        segments=self.torch.cuda.memory_snapshot(mempool_id=pool,include_traces=False)
        require(segments and all(tuple(x['segment_pool_id'])==pool for x in segments),'Exact private graph-pool segments')
        s.graph_bytes[key]=sum(x.untyped_storage().nbytes() for x in entry['inputs'])+sum(x['total_size'] for x in segments)
        extra=(3 if self.rank in (0,1,5) else 2)*2**30
        whole=(30 if self.rank in (0,1,5) else 22)*2**30
        require(sum(s.graph_bytes.values())<=extra,'Unchanged explicit extra graph/static residency cap')
        require(self.torch.cuda.memory_reserved(inputs[0].device)<=whole,'Unchanged whole reserved-memory cap')
        return True
    def visit(self,q,k,v,window):
        # Runs inside the original no-grad autograd forward and strict region.
        step=self.owner.step
        if self.protocol.current_phase!='forward' or self.raw.current_layer!=0 or step>6:return
        require(window==1024 and step==len(self.seen),'One every-rank original layer0 boundary for warm0 then Adam1..6')
        require(self.owner.active=='forward' and self.schedule.native is not self.schedule,'Original active manual forward region')
        batch=0 if step==0 else step-1
        require(q.shape[2]==self.lengths[self.rank][batch],'Exact unchanged placement batch/T before any boundary')
        began=time.perf_counter();created=[]
        try:
            self.drain()
            # All prefetch/consumer work is complete before crossing raw group.
            self.dist.barrier(group=self.raw.group,device_ids=[self.raw.device.index])
            self.barrier_calls+=1
            self.torch.cuda.synchronize(self.raw.device)
            self.host_join(step,'all_raw_barriers_complete')
            # No NCCL collective is issued from here until all ranks finish capture.
            if 'forward' in self.phases:
                if self.prepare('forward',(q,k,v)):created.append('forward')
            if 'vjp' in self.phases:
                dummy=self.torch.zeros((1,q.shape[2],32,256),dtype=q.dtype,device=q.device)
                if self.prepare('vjp',(q,k,v,dummy)):created.append('vjp')
                del dummy
            self.torch.cuda.synchronize(self.raw.device)
            self.host_join(step,'all_graph_captures_complete')
            self.seen.append(step)
            self.records.append(dict(step=step,layer=0,phase='forward',created=created,seconds=time.perf_counter()-began,
                dummy_gO='zero BF16 capture fixture only; real incoming gradient copied on each VJP replay',
                extra_graph_resident_bytes=sum(self.schedule.graph_bytes.values())))
        except BaseException as error:
            self.failed=True;self.schedule.failed=True;self.raw.poison('attention_graph_capture_boundary',error)
            raise
    def close(self):
        for target,name,old in reversed(self.restore):setattr(target,name,old)
        self.restore.clear()
        # Raw failure retention remains owned by original raw cleanup; no slot retire here.
        self.schedule.close()

def install(owner,protocol,store,run_key,*,phases=('forward','vjp'),root_admitted=False):
    require(root_admitted is True,'Held until operation, communicator protocol and fit admission')
    require(hashlib.sha256(CONFIG.read_bytes()).hexdigest()==CONFIG_SHA,'Exact model layer-type configuration')
    coordinator=Coordinator(owner,protocol,store,run_key,phases)
    module,original,changed=successor()
    schedule=module.attach(owner,rank=owner.rank,boundary=lambda *_:None,phases=phases,root_admitted=True)
    coordinator.schedule=schedule
    coordinator.lengths=module.LENGTHS
    klass=owner.private.backward_class
    old=klass.__dict__['forward'];require(isinstance(old,staticmethod),'Original Centered static forward')
    src=textwrap.dedent(inspect.getsource(old.__func__))
    require(src.startswith('@staticmethod\n'),'Exact original static forward source')
    src=src[len('@staticmethod\n'):]
    before='    with owner.region("forward", window):\n        return owner.core.forward(q,k,v,window)'
    after='    with owner.region("forward", window):\n        _coordinator.visit(q,k,v,window)\n        return owner.core.forward(q,k,v,window)'
    require(src.count(before)==1,'Exact current Owner forward/core seam')
    revised=src.replace(before,after,1);require(revised.replace(after,before,1)==src,'Whole Owner forward inverse')
    ns={**old.__func__.__globals__,**inspect.getclosurevars(old.__func__).nonlocals,'_coordinator':coordinator}
    exec(compile(revised,__file__+':original_Owner_forward_inverse','exec'),ns)
    coordinator.restore.append((klass,'forward',old));klass.forward=staticmethod(ns['forward'])
    old_interface=owner.private.tiled_attention_forward
    def checked(module,q,k,v,*args,**kwargs):
        require(module.layer_idx==protocol.owner.current_layer,'Actual registry layer identity joins raw current layer')
        return old_interface(module,q,k,v,*args,**kwargs)
    # The registry has already installed old_interface; replace the exact entry too.
    require(owner.registry[owner.native.NAME] is old_interface,'Exact live original manual registry entry')
    coordinator.restore.append((owner.private,'tiled_attention_forward',old_interface))
    owner.private.tiled_attention_forward=checked
    owner.registry.register(owner.native.NAME,checked)
    coordinator.registry_original=old_interface
    coordinator.owner_forward_source=(src,revised)
    return coordinator


def bind_route(route,run_key,*,phases=('forward','vjp'),root_admitted=False):
    """Wrap the actual ReadyV4/composed namespace after original readiness."""
    require(root_admitted is True,'Separate root source/operation/fit admission required')
    old_ready=route.namespace['raw_training_ready'];gpu=route.route.worker.base
    def ready(policy):
        result=old_ready(policy)
        require(gpu.ACTIVE['training_ready'] and len(gpu.STRICT_SCOPES)==1,'Complete original raw/manual/MLP readiness')
        scope=gpu.ACTIVE['scope'];manual=gpu.STRICT_SCOPES[0]
        require(scope.policy is policy and scope.protocol.owner is scope.owner,'Exact live raw protocol identity')
        store=route.runtime.dist.distributed_c10d._get_default_store()
        coordinator=install(manual,scope.protocol,store,run_key,phases=phases,root_admitted=True)
        old_finish=manual.finish
        def finish(_owner,completed):
            primary=None
            try:
                record=old_finish(completed)
                if completed:require(coordinator.seen==list(range(min(manual.step,6)+1)),'All planned rank boundaries retained')
                record['attention_graph_boundary']=dict(records=coordinator.records,raw_barrier_calls=coordinator.barrier_calls,
                    extra_raw_Work_waits=coordinator.raw_work_waits,extra_ready_waits=coordinator.ready_waits,
                    extra_consumer_waits=coordinator.consumer_waits,failed=coordinator.failed,
                    graph_keys=len(coordinator.schedule.entries),graph_resident_bytes=sum(coordinator.schedule.graph_bytes.values()))
                return record
            except BaseException as error:
                primary=error;raise
            finally:
                try:coordinator.close()
                except BaseException as secondary:
                    if primary is None:raise
                    primary.add_note('Attention graph cleanup failure: '+repr(secondary))
                    manual.secondary_errors.append(dict(stage='attention_graph_cleanup',error=repr(secondary)))
        manual.finish=MethodType(finish,manual)
        route.attention_graph_coordinator=coordinator
        return result
    route.namespace['raw_training_ready']=ready
    return route
