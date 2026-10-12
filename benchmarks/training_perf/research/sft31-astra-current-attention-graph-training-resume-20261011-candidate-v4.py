"""Held warm/reset/Adam1-only successor: shared abort, fresh attempt, rollback."""
import hashlib, importlib.util, json, time, uuid
from pathlib import Path
from types import MethodType, ModuleType
H=Path(__file__).resolve().parent
V3=H/'sft31-astra-current-attention-graph-training-resume-20261011-candidate-v3.py'
V3_SHA='0b61e3454c89da00c13ef00e7e298053880b1428a14f5e505feed276b167cdc3'

def require(ok,message):
    if not ok:raise ValueError(message)

def load():
    require(hashlib.sha256(V3.read_bytes()).hexdigest()==V3_SHA,'Immutable coordinated source V3')
    spec=importlib.util.spec_from_file_location('private_graph_V3_for_V4',V3)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

base=load()

class Coordinator(base.Coordinator):
    def __init__(self,*args,attempt_id):
        super().__init__(*args)
        require(isinstance(attempt_id,str) and uuid.UUID(hex=attempt_id).hex==attempt_id,'Root-provided fresh UUID attempt_id, separate from reusable job label')
        self.attempt_id=attempt_id;self.run_key=args[3]
        self.prefix=f'{self.run_key}/{attempt_id}/attention-capture-v4'
        self.abort_key=self.prefix+'/abort';self.status_records=[];self.first_error=None
        self.claimed=False;self.peak_records=[];self.host_deadline_seconds=30;self.prepared_phases=set()
    def fail(self,stage,error):
        if self.first_error is None:self.first_error=error
        self.failed=True
        if self.schedule is not None:self.schedule.failed=True
        self.raw.poison('attention_graph_'+stage,error)
        payload=json.dumps(dict(rank=self.rank,stage=stage,type=type(error).__name__,message=str(error)[:2048]))
        try:
            self.store.compare_set(self.abort_key,'',payload)
            if not self.claimed:self.store.compare_set(self.run_key+'/attention-init-abort','',payload)
        except BaseException as secondary:error.add_note('Shared abort publication failed: '+repr(secondary))
    def check_abort(self):
        if self.store.check([self.abort_key]):
            record=self.store.get(self.abort_key)
            if isinstance(record,bytes):record=record.decode()
            if self.first_error is not None:raise self.first_error
            raise RuntimeError('Peer graph boundary failed: '+record)
    def stage(self,step,name,fn):
        """Each rank reports success OR publishes a shared abort; bounded host gate."""
        try:
            self.check_abort()
            value=fn()
            key=f'{self.prefix}/{step}/{name}/'
            self.store.set(key+str(self.rank),json.dumps(dict(ok=True,rank=self.rank,attempt_id=self.attempt_id)))
            deadline=time.monotonic()+self.host_deadline_seconds
            keys=[key+str(rank) for rank in range(6)]
            while True:
                self.check_abort()
                if self.store.check(keys):
                    records=[json.loads(self.store.get(k)) for k in keys]
                    require(all(r['ok'] is True and r['rank']==rank and r['attempt_id']==self.attempt_id for rank,r in enumerate(records)),'Exact all-rank current-attempt status cohort')
                    break
                if time.monotonic()>=deadline:raise TimeoutError('All-rank '+name+' status deadline')
                time.sleep(0.01)
            self.status_records.append(dict(step=step,stage=name,all_ranks_ok=True))
            return value
        except BaseException as error:
            self.fail(name,error);raise
    def claim(self):
        # Fresh per-rank challenges prevent stale rank0 witnesses from satisfying
        # even an accidental same-run-key / same-attempt-id retry.
        challenge=uuid.uuid4().hex
        request=self.run_key+'/attention-request/'
        reply=self.run_key+'/attention-witness/'+challenge
        init_abort=self.run_key+'/attention-init-abort'
        self.store.set(request+str(self.rank),json.dumps(dict(challenge=challenge,attempt_id=self.attempt_id)))
        deadline=time.monotonic()+self.host_deadline_seconds
        def wait(keys):
            while not self.store.check(keys):
                if self.store.check([init_abort]):raise RuntimeError('Attempt initialization aborted: '+str(self.store.get(init_abort)))
                self.check_abort()
                if time.monotonic()>=deadline:raise TimeoutError('Fresh attempt claim witness deadline')
                time.sleep(0.01)
        if self.rank==0:
            token=self.attempt_id+':'+uuid.uuid4().hex
            value=self.store.compare_set(self.run_key+'/attention-claim','',token)
            if isinstance(value,bytes):value=value.decode()
            require(value==token,'One-time atomic run-key claim; reused run_key refused')
            keys=[request+str(rank) for rank in range(6)];wait(keys)
            requests=[json.loads(self.store.get(k)) for k in keys]
            require(all(r['attempt_id']==self.attempt_id for r in requests),'All-rank root-attempt identity witness')
            for r in requests:self.store.set(self.run_key+'/attention-witness/'+r['challenge'],json.dumps(dict(attempt_id=self.attempt_id,token=token)))
        wait([reply]);witness=json.loads(self.store.get(reply))
        require(witness['attempt_id']==self.attempt_id,'Fresh rank0 claim witness matches this attempt')
        self.prefix=f"{self.run_key}/{witness['token']}/attention-capture-v4"
        self.abort_key=self.prefix+'/abort';self.claimed=True
    def peak(self):
        cuda=self.torch.cuda;d=self.raw.device
        return dict(allocated=cuda.memory_allocated(d),reserved=cuda.memory_reserved(d),
                    peak_allocated=cuda.max_memory_allocated(d),peak_reserved=cuda.max_memory_reserved(d))
    def allocator_check(self):
        cuda=self.torch.cuda;whole=(30 if self.rank in (0,1,5) else 22)*2**30
        enforced=cuda.get_per_process_memory_fraction(self.raw.device)*cuda.get_device_properties(self.raw.device).total_memory
        require(enforced<=whole+1,'Original outer allocator must already enforce unchanged whole-device cap; no allocator mutation here')
        peak=self.peak()
        require(peak['peak_allocated']<=whole and peak['peak_reserved']<=whole,'Whole history including preparation under original memory cap')
        return enforced
    def prepare(self,phase,inputs):
        if self.schedule.key(phase,inputs,1024) in self.schedule.entries:return False
        before=self.peak();resident_before=sum(self.schedule.graph_bytes.values())
        fresh=super().prepare(phase,inputs)
        after=self.peak();whole=(30 if self.rank in (0,1,5) else 22)*2**30
        extra=(3 if self.rank in (0,1,5) else 2)*2**30
        # No resetting original peak counters. Historical high-water may make
        # this conservative screen reject; it cannot hide a transient over-cap.
        bound=resident_before+max(0,after['peak_allocated']-before['allocated'],after['peak_reserved']-before['reserved'])
        self.peak_records.append(dict(phase=phase,fresh=fresh,before=before,after=after,
            conservative_extra_peak_bound_bytes=bound,extra_cap_bytes=extra,whole_cap_bytes=whole))
        require(after['peak_allocated']<=whole and after['peak_reserved']<=whole,'Preparation transient max allocated/reserved within unchanged cap')
        require(bound<=extra,'Conservative retained-plus-transient extra cap; no peak reset')
        if fresh:self.prepared_phases.add(phase)
        return fresh
    def visit(self,q,k,v,window):
        step=self.owner.step
        if self.protocol.current_phase!='forward' or self.raw.current_layer!=0:return
        began=time.perf_counter();created=[]
        def preflight():
            require(step in (0,1) and step==len(self.seen),'N1 screen only: warm0/reset/Adam1, no later step')
            require(window==1024 and self.owner.active=='forward','Original strict local forward region')
            require(q.shape[2]==self.lengths[self.rank][0],'Unchanged first selected batch on both visits')
            t=q.shape[2]
            shapes=((1,32,t,256),(1,16,t,256),(1,16,t,256))
            strides=((8192*t,256,8192,1),(4096*t,256,4096,1),(4096*t,256,4096,1))
            require(all(tuple(x.shape)==shape and tuple(x.stride())==stride for x,shape,stride in zip((q,k,v),shapes,strides)),'Exact local layout validated before drain or capture')
            self.schedule.key('forward',(q,k,v),1024)
            self.allocator_check()
            if not self.claimed:self.claim()
        def barrier():
            self.dist.barrier(group=self.raw.group,device_ids=[self.raw.device.index]);self.barrier_calls+=1
            self.torch.cuda.synchronize(self.raw.device)
        def capture():
            before=self.peak();resident_before=sum(self.schedule.graph_bytes.values())
            if 'forward' in self.phases and self.prepare('forward',(q,k,v)):created.append('forward')
            if 'vjp' in self.phases and 'vjp' not in self.prepared_phases:
                dummy=self.torch.zeros((1,q.shape[2],32,256),dtype=q.dtype,device=q.device)
                try:
                    if self.prepare('vjp',(q,k,v,dummy)):created.append('vjp')
                finally:del dummy
            self.torch.cuda.synchronize(self.raw.device)
            after=self.peak();extra=(3 if self.rank in (0,1,5) else 2)*2**30
            whole=(30 if self.rank in (0,1,5) else 22)*2**30
            bound=resident_before+(max(0,after['peak_allocated']-before['allocated'],after['peak_reserved']-before['reserved']) if created else 0)
            self.peak_records.append(dict(phase='whole_capture_boundary_including_dummy',before=before,after=after,conservative_extra_peak_bound_bytes=bound))
            require(bound<=extra and after['peak_allocated']<=whole and after['peak_reserved']<=whole,'Whole preparation including dummy and native warmup transient peaks')
        try:
            self.stage(step,'preflight',preflight)
            self.stage(step,'drained',self.drain)
            self.stage(step,'raw_barrier_complete',barrier)
            self.stage(step,'capture_complete',capture)
            self.seen.append(step)
            self.records.append(dict(step=step,layer=0,phase='forward',created=created,seconds=time.perf_counter()-began,
                dummy_gO='zero BF16 capture fixture; productive replay copies real incoming gradient',
                extra_graph_resident_bytes=sum(self.schedule.graph_bytes.values())))
        except BaseException as error:
            # Also covers errors constructing/executing a stage; retain first local error.
            if self.first_error is None:self.fail('visit',error)
            raise

def bounded_successor():
    _,original,changed=base.successor()
    before='op.GRAPH_CAP=len(lengths)*len(phases);op.GPU_BYTES_CAP=whole_cap'
    after='op.GRAPH_CAP=len(phases);op.GPU_BYTES_CAP=whole_cap'
    require(changed.count(before)==1,'Exact N1 bound only, original shape inventory unchanged')
    final=changed.replace(before,after,1)
    require(final.replace(after,before,1)==changed,'Whole N1 graph-count inverse')
    additions=(("self.native_fallbacks={'forward':0,'vjp':0}","self.native_fallbacks={'forward':0,'vjp':0};self.graph_replays={'forward':0,'vjp':0}"),
        ('            return super().invoke(phase,inputs,window)', '            result=super().invoke(phase,inputs,window)\n            self.graph_replays[phase]+=1\n            return result'))
    saved=final
    for a,b in additions:
        require(final.count(a)==1,'Exact replay count seam');final=final.replace(a,b,1)
    inverse=final
    for a,b in reversed(additions):inverse=inverse.replace(b,a,1)
    require(inverse==saved,'Replay counters do not change operation or fallback body')
    module=ModuleType('private_N1_bounded_attention_schedule');module.__file__=str(base.V2)
    exec(compile(final,str(base.V2)+':N1_graph_count_inverse','exec'),vars(module))
    return module,original,final

def install(owner,protocol,store,run_key,attempt_id,*,phases=('forward','vjp'),root_admitted=False):
    require(root_admitted is True,'No runtime authority without root operation/source/fit admission')
    klass=owner.private.backward_class
    saved=dict(core=owner.core,forward=klass.__dict__['forward'],interface=owner.private.tiled_attention_forward,
               registry=owner.registry[owner.native.NAME])
    require(saved['registry'] is saved['interface'],'Validate registry ownership before any mutation')
    holder=[];module=load()
    def factory(*args):
        c=Coordinator(*args,attempt_id=attempt_id);holder.append(c);return c
    module.Coordinator=factory
    module.successor=bounded_successor
    try:
        return module.install(owner,protocol,store,run_key,phases=phases,root_admitted=True)
    except BaseException as primary:
        c=holder[0] if holder else None
        if c is not None:c.fail('install',primary)
        # Restore exact snapshots regardless of how far V3 installation progressed.
        actions=[lambda:owner.registry.register(owner.native.NAME,saved['registry']),
                 lambda:setattr(owner.private,'tiled_attention_forward',saved['interface']),
                 lambda:setattr(klass,'forward',saved['forward']),lambda:setattr(owner,'core',saved['core'])]
        if c is not None and c.schedule is not None:actions.append(c.schedule.close)
        for action in actions:
            try:action()
            except BaseException as secondary:primary.add_note('Graph install rollback failure: '+repr(secondary))
        raise

def bind_route(route,run_key,attempt_id,*,phases=('forward','vjp'),root_admitted=False):
    require(root_admitted is True,'Held N1 training route')
    old_ready=route.namespace['raw_training_ready'];gpu=route.route.worker.base
    def ready(policy):
        result=old_ready(policy)
        require(gpu.ACTIVE['training_ready'] and len(gpu.STRICT_SCOPES)==1,'Original composed ready succeeded')
        scope=gpu.ACTIVE['scope'];manual=gpu.STRICT_SCOPES[0]
        require(scope.policy is policy and scope.protocol.owner is scope.owner,'Exact live protocol')
        c=install(manual,scope.protocol,route.runtime.dist.distributed_c10d._get_default_store(),run_key,attempt_id,
                  phases=phases,root_admitted=True)
        old_finish=manual.finish
        def finish(_owner,completed):
            primary=None
            try:
                record=old_finish(completed)
                if completed:require(manual.step==1 and c.seen==[0,1] and c.barrier_calls==2,'Complete warm/reset/Adam1 boundary cohort only')
                record['attention_graph_boundary']=dict(attempt_id=attempt_id,records=c.records,status_records=c.status_records,
                    raw_barrier_calls=c.barrier_calls,peak_records=c.peak_records,failed=c.failed,
                    graph_keys=len(c.schedule.entries),extra_graph_resident_bytes=sum(c.schedule.graph_bytes.values()),
                    graph_replays=dict(c.schedule.graph_replays),native_fallbacks=dict(c.schedule.native_fallbacks),
                    extra_raw_Work_waits=c.raw_work_waits,extra_ready_waits=c.ready_waits,extra_consumer_waits=c.consumer_waits,
                    extra_FSDP_drain_calls=len(c.records))
                return record
            except BaseException as error:primary=error;raise
            finally:
                try:c.close()
                except BaseException as secondary:
                    if primary is None:raise
                    primary.add_note('Graph cleanup failure: '+repr(secondary))
                    manual.secondary_errors.append(dict(stage='attention_graph_cleanup',error=repr(secondary)))
        try:manual.finish=MethodType(finish,manual)
        except BaseException as primary:
            c.fail('finish_install',primary)
            try:
                c.close();manual.core=c.schedule.native
                manual.registry.register(manual.native.NAME,c.registry_original)
            except BaseException as secondary:primary.add_note('Finish install rollback failure: '+repr(secondary))
            raise
        route.attention_graph_coordinator=c
        return result
    route.namespace['raw_training_ready']=ready
    return route
