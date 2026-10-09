"""CPU-only generated-source and packet/event ownership tests; no framework import."""
import ast
from contextlib import contextmanager
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import sft31_packed_one_ahead_screen_v2 as screen
import sft31_packed_one_ahead_v2 as prototype


def require(value,message):
    if not value:raise RuntimeError(message)


def fails(call,message):
    try:call()
    except RuntimeError:return
    raise RuntimeError(message)


def transport_restores():
    source=HERE/'sft31-packed-layer-owner-v1.draft.py'
    original=ast.parse(source.read_text())
    changed=screen.transport_tree(source)
    install=next(n for n in changed.body if isinstance(n,ast.FunctionDef) and n.name=='install_transport')
    install.body=[n for n in install.body if ast.unparse(n) not in (
        '_prefetch = _OneAhead(owner, resident, descriptors, events, torch, dist)',
        'owner.packed_prefetch = _prefetch')]
    acquire=next(n for n in install.body if isinstance(n,ast.FunctionDef) and n.name=='acquire')
    restored=[]
    for n in acquire.body:
        if isinstance(n,ast.Assign) and ast.unparse(n)=='gathered = _prefetch.acquire_packet(layer, local, WORLD)':
            restored.extend(ast.parse('gathered = local.new_empty(WORLD * local_bytes)\ndist.all_gather_into_tensor(gathered, local)').body)
        else:
            if isinstance(n,ast.For):
                n.body=[item.body[0] if isinstance(item,ast.If) and ast.unparse(item.test)=='_validate_weights' else item for item in n.body]
            restored.append(n)
    acquire.body=restored
    close=next(n for n in install.body if isinstance(n,ast.FunctionDef) and n.name=='close')
    require(ast.unparse(close.body[0])=="transport['prefetch'] = _prefetch.close()",'Missing closure seam')
    close.body=close.body[1:]
    require(ast.dump(changed)==ast.dump(original),'Original packet decode/native/lifetime AST changed beyond declared seams')


def generated_rank_checks():
    existing=screen.load('cpu_reference_trace',screen.TRACE).prepared()
    base=screen.prepared()
    changed=ast.fix_missing_locations(copy.deepcopy(base.generated_rank_AST))
    ast.fix_missing_locations(base.generated_rank_AST)
    changed.body=[n for n in changed.body if not (
        isinstance(n,ast.Expr) and ast.unparse(n)=='_install_collective_observers(dist)' or
        isinstance(n,ast.Expr) and 'launch ordering required' in ast.unparse(n))]
    pre=next(n for n in ast.walk(changed) if isinstance(n,ast.FunctionDef) and n.name=='pre_backward')
    require(ast.unparse(pre.body[-2])=='_result = old_pre(state, *args, **kwargs)' and
            ast.unparse(pre.body[-1])=='return _after_pre_backward(state, layer_ids, _result)',
            'Original FSDP callback is not completed before prefetch seam')
    pre.body[-2:]=ast.parse('return old_pre(state, *args, **kwargs)').body
    loop=next(n for n in ast.walk(changed) if isinstance(n,ast.For) and isinstance(n.target,ast.Tuple)
              and [getattr(x,'id',None) for x in n.target.elts]==['case','lengths'])
    require(sum(ast.unparse(n)=='_begin_case(case)' for n in loop.body)==1,'Missing/duplicate per-case admission')
    loop.body=[n for n in loop.body if ast.unparse(n)!='_begin_case(case)' and
               ast.unparse(n)!='if _STATE[\'stop\']:\n    break']
    require(ast.dump(changed)==ast.dump(existing.generated_rank_AST),'Original math/checkpoint/export/finite guards changed')
    begin_index=next(i for i,n in enumerate(base.generated_rank_AST.body) if isinstance(n,ast.Assign)
                     and ast.unparse(n.targets[0])=='layer_ids')
    require(begin_index>=0,'Original actual module-to-layer map missing')
    loop=next(n for n in ast.walk(base.generated_rank_AST) if isinstance(n,ast.For) and isinstance(n.target,ast.Tuple)
              and [getattr(x,'id',None) for x in n.target.elts]==['case','lengths'])
    statements=[loop.body[0]]+[n for n in loop.body if isinstance(n,ast.Assign) and
                isinstance(n.targets[0],ast.Name) and n.targets[0].id in ('tokens','generator')]
    require(len(statements)==3,'Actual generated fixture statements incomplete')
    class Generator:
        def __init__(self,device):require(device=='cpu','Wrong fixture generator device')
        def manual_seed(self,seed):self.seed=seed;return self
    fixture=[]
    for case,lengths in enumerate(base.LENGTHS):
        for rank in range(6):
            ns={'torch':SimpleNamespace(Generator=Generator),'case':case,'rank':rank,
                'lengths':lengths,'_case_geometry':screen.geometry}
            exec(compile(ast.fix_missing_locations(ast.Module(body=copy.deepcopy(statements),type_ignores=[])),
                '<actual-generated-fixture>','exec'),ns)
            origin,old_case=screen.geometry(case,rank)
            require(ns['generator'].seed==103+origin+100*old_case and ns['tokens']==lengths[rank],'Actual fixture mismatch')
            fixture.append({'case':case,'rank':rank,'tokens':ns['tokens'],'seed':ns['generator'].seed})
    require(len(base.LENGTHS)==17 and screen.ABBA==('control','candidate','candidate','control'),'Screen budget/ABBA changed')
    command=next(n for n in ast.walk(base.generated_controller_AST) if isinstance(n,ast.Assign) and ast.unparse(n.targets[0])=='command')
    require(command.value.elts[6].value=='--','Torchrun separator missing')
    mode=next(n for n in ast.walk(base.generated_controller_AST) if isinstance(n,ast.For) and ast.unparse(n.target)=='mode')
    require(ast.unparse(mode.iter)=="('screen',)",'Multiple expensive fresh groups admitted')
    return fixture


def packet_state_tests():
    log=[]
    class Stream:
        def __init__(self,device=None):self.cuda_stream=11 if device is None else 12
        def wait_stream(self,other):log.append(('wait_stream',self.cuda_stream,other.cuda_stream))
        def wait_event(self,event):log.append(('wait_event',self.cuda_stream,event.stream.cuda_stream))
        def synchronize(self):log.append(('synchronize',self.cuda_stream))
    compute=Stream()
    current=[compute]
    class Tensor:
        def __init__(self,size):self.size=size
        def numel(self):return self.size
        def element_size(self):return 1
        def new_empty(self,size):log.append(('allocate',size,current[0].cuda_stream));return Tensor(size)
        def record_stream(self,stream):log.append(('record_stream',self.size,stream.cuda_stream))
    class Event:
        def record(self,stream):self.stream=stream;log.append(('event_ready',stream.cuda_stream))
    @contextmanager
    def using(stream):
        old=current[0];current[0]=stream
        try:yield
        finally:current[0]=old
    cuda=SimpleNamespace(Stream=Stream,Event=Event,current_stream=lambda:current[0],stream=using)
    class Work:
        def wait(self):log.append(('work_wait',current[0].cuda_stream))
    def gather(output,local,async_op=False):
        log.append(('gather',local.size,async_op,current[0].cuda_stream));return Work() if async_op else None
    owner=SimpleNamespace(expected=None,entries={4:[],5:[]},phase='idle',current=None,full={},cursor=0,device='cuda:2')
    resident={5:Tensor(50064336),4:Tensor(44904384)}
    events=[]
    actor=prototype.OneAhead(owner,resident,{},events,SimpleNamespace(cuda=cuda),SimpleNamespace(all_gather_into_tensor=gather))
    for enabled in (False,True):
        actor.begin_case(enabled)
        owner.phase='training';owner.expected=[5,4];owner.cursor=0
        a=actor.acquire_packet(5,resident[5],6)
        require(a.numel()==300386016,'First layer packet size changed')
        owner.current=5;owner.full={'current':object()};owner.cursor=1
        log.append(('original_fsdp_adapter5_and_prefetch4_completed',))
        actor.after_fsdp_pre_backward(5)
        if enabled:
            require(actor.pending is not None and actor.pending['buffer'].numel()==269426304,'Pending compressed budget wrong')
            fails(lambda:actor.begin_case(False),'Pending packet crossed case boundary')
            fails(lambda:actor.after_fsdp_pre_backward(5),'Duplicate prefetch accepted')
            fails(lambda:actor.acquire_packet(5,resident[5],6),'Wrong pending layer consumed')
        log.append(('current_layer5_native_VJP',))
        owner.current=None;owner.full={}
        b=actor.acquire_packet(4,resident[4],6)
        require(b.numel()==269426304 and actor.pending is None,'Next packet not consumed exactly once')
        owner.current=4;owner.full={'current':object()};owner.cursor=2
        actor.after_fsdp_pre_backward(4)
        owner.current=None;owner.full={};owner.phase='idle';owner.expected=None
    report=actor.close()
    require(report['maximum_pending_compressed_bytes']==269426304 and report['decoded_dense_layers_ahead']==0,'Memory contract failed')
    require([(r['layer'],r['asynchronous']) for r in report['issue_ledger']]==[(5,False),(4,False),(5,False),(4,True)],'Packed collective count/order changed')
    side_wait=next(i for i,row in enumerate(log) if row[0]=='work_wait')
    ready=next(i for i,row in enumerate(log) if row[0]=='event_ready')
    consume=next(i for i,row in enumerate(log) if row[0]=='wait_event')
    require(side_wait<ready<consume and log[side_wait][1]==12 and log[consume][1]==11,'Wrong stream readiness ordering')
    # Wrong boundary, missing prefetch, over-budget and changed issue thread reject.
    actor.begin_case(True);owner.phase='training';owner.expected=[5,4];owner.current=None;owner.cursor=0
    fails(lambda:actor.after_fsdp_pre_backward(5),'Unacquired decoded layer boundary accepted')
    fails(lambda:actor.acquire_packet(4,resident[4],6),'Missed prefetch accepted')
    owner.current=5;owner.cursor=1;actor.seen_pre=set();actor.resident[4]=Tensor(prototype.MAX_PENDING_BYTES//6+1)
    fails(lambda:actor.after_fsdp_pre_backward(5),'Oversized pending packet accepted')
    return {'mock_log':log,'max_pending_bytes':report['maximum_pending_compressed_bytes'],
        'readiness_wait_stream':11,'work_wait_stream':12,'ledger':report['issue_ledger']}


def observer_test():
    screen.STATE.update(phase='timed_ROI',case=1,arm='control',collective_issue_ledger=[],collective_originals={})
    tensor=SimpleNamespace(numel=lambda:7,element_size=lambda:2)
    result=object();calls=[]
    def direct(*args,**kwargs):calls.append((args,kwargs));return result
    group=SimpleNamespace(group_name='fsdp-mesh')
    dist=SimpleNamespace(group=SimpleNamespace(WORLD=SimpleNamespace(group_name='world')),
        all_gather_single=direct,reduce_scatter_single=direct)
    def alias(*args,**kwargs):return dist.all_gather_single(*args,**kwargs)
    dist.all_gather_into_tensor=alias
    screen.install_collective_observers(dist)
    require(dist.all_gather_into_tensor(tensor,tensor,group=group,async_op=True) is result,'Observer changed original result')
    require(len(calls)==1 and len(screen.STATE['collective_issue_ledger'])==1,'Alias observer duplicated actual operation')
    require(screen.STATE['collective_issue_ledger'][0]['group']=='fsdp-mesh','Actual group identity not retained')
    returned=object();state=SimpleNamespace(_modules=[group])
    events=[]
    screen.STATE['owner']=SimpleNamespace(packed_prefetch=SimpleNamespace(after_fsdp_pre_backward=lambda layer:events.append(layer)))
    require(screen.after_pre_backward(state,{id(group):5},returned) is returned and events==[5],'FSDP original result was changed')
    return True


def actual_subset_lifecycle_test():
    """Execute the ACTUAL subset constructor/begin/end against metadata-only mocks."""
    from types import ModuleType
    owner_source=HERE/'sft31_layer_backward_owner_v1.draft.py'
    subset_source=HERE/'sft31_layer_owner_checkpoint_probe_v1.py'
    owner_class=next(n for n in ast.parse(owner_source.read_text()).body
                     if isinstance(n,ast.ClassDef) and n.name=='LayerOwner')
    class Stream:
        cuda_stream=11
        def __init__(self,device=None):pass
        def wait_stream(self,stream):pass
        def wait_event(self,event):pass
        def synchronize(self):pass
    class Event:
        def record(self,stream):pass
    @contextmanager
    def using(stream):yield
    fake=ModuleType('torch')
    fake.bfloat16='BF16';fake.device=lambda kind,index=None:f'{kind}:{0 if index is None else index}'
    fake.cuda=SimpleNamespace(current_device=lambda:0,current_stream=lambda:Stream(),
        Stream=Stream,Event=Event,stream=using)
    class Shard:
        def __init__(self,index):self.index=index
        def __eq__(self,other):return isinstance(other,Shard) and self.index==other.index
    class DTensor:
        def __init__(self,shape):
            self.shape=tuple(shape);self.placements=(Shard(0),);self.requires_grad=False
            self.is_meta=False;self.dtype=fake.bfloat16;self._version=0
    tensor_module=ModuleType('torch.distributed.tensor');tensor_module.DTensor=DTensor;tensor_module.Shard=Shard
    originals={name:sys.modules.get(name) for name in ('torch','torch.distributed','torch.distributed.tensor')}
    sys.modules.update({'torch':fake,'torch.distributed':ModuleType('torch.distributed'),
                        'torch.distributed.tensor':tensor_module})
    try:
        namespace={'torch':fake,'DTensor':DTensor,'Shard':Shard}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[copy.deepcopy(owner_class)],type_ignores=[])),
            str(owner_source)+':actual-LayerOwner-CPU-lifecycle','exec'),namespace)
        helper=SimpleNamespace(LayerOwner=namespace['LayerOwner'])
        subset=screen.load('actual_subset_lifecycle_only',subset_source)
        metadata=json.loads((HERE/'sft31-packed-overlap-trace-v2-plan.json').read_text())
        modules=[]
        for layer in metadata['layers']:
            for row in layer['projections']:
                modules.append(SimpleNamespace(weight=DTensor(row['shape']),
                    _actor_native_marlin_spec={'layer':layer['actual_layer'],'stem':row['stem'],'shape':row['shape']}))
        class Layer:
            def register_forward_hook(self,hook):return SimpleNamespace(remove=lambda:None)
        policy=SimpleNamespace(text_model=SimpleNamespace(layers=[Layer(),Layer()]),modules=lambda:iter(modules))
        events=[];owner=subset.subset_owner(helper,policy,events)
        class Packet:
            def __init__(self,size):self.size=size
            def numel(self):return self.size
            def new_empty(self,size):return Packet(size)
            def record_stream(self,stream):pass
        class Dense:pass
        resident={4:Packet(44904384),5:Packet(50064336)}
        dist=SimpleNamespace(all_gather_into_tensor=lambda *a,**k:SimpleNamespace(wait=lambda:None))
        actor=prototype.OneAhead(owner,resident,{},events,fake,dist)
        require(owner.expected is None and owner.phase=='idle','Actual constructor lifecycle differs')
        states=[]
        for enabled in (False,True):
            actor.begin_case(enabled)
            states.append({'boundary':'before_actual_begin','expected':owner.expected,'phase':owner.phase})
            fails(lambda:actor.acquire_packet(5,resident[5],6),'Missing active schedule admitted')
            owner.begin_backward_step()
            require(owner.expected==[5,4] and owner.phase=='training','Actual subset begin did not set5,4')
            saved=owner.expected;owner.expected=[4,5]
            fails(lambda:actor.acquire_packet(5,resident[5],6),'Wrong actual schedule admitted')
            fails(lambda:actor.after_fsdp_pre_backward(5),'Wrong FSDP active schedule admitted')
            owner.expected=saved
            actor.acquire_packet(5,resident[5],6)
            owner.full={'current':Dense()};owner.current=5;owner.cursor=1
            actor.after_fsdp_pre_backward(5)
            owner.release()  # Actual weakref release must still pass.
            actor.acquire_packet(4,resident[4],6)
            owner.full={'current':Dense()};owner.current=4;owner.cursor=2
            actor.after_fsdp_pre_backward(4)
            owner.end_backward_step()
            require(owner.expected is None and owner.phase=='idle' and not owner.full,
                    'Actual subset end did not restore idle None')
            states.append({'boundary':'after_actual_end','expected':owner.expected,'phase':owner.phase})
        actor.close()
        return {'actual_original_subset_constructor_and_super_begin_and_subset_end_executed':True,
            'none_to_5_4_to_none_states':states,'missing_and_wrong_active_schedules_rejected':True,
            'source_sha256':{str(p):screen.sha(p) for p in (owner_source,subset_source)}}
    finally:
        for name,value in originals.items():
            if value is None:sys.modules.pop(name,None)
            else:sys.modules[name]=value


def main(output):
    require('torch' not in sys.modules,'CPU proof unexpectedly imported Torch')
    transport_restores()
    fixtures=generated_rank_checks()
    packets=packet_state_tests()
    observer_test()
    lifecycle=actual_subset_lifecycle_test()
    require('torch' not in sys.modules,'CPU proof initialized framework')
    report={'status':'CPU_PREPARATION_PASS_GPU_UNMEASURED','GPU_calls':0,
        'original_transport_AST_restores':True,'original_generated_rank_math_AST_restores':True,
        'actual_generated_fixture_statements_102':fixtures,'packet_state_machine':packets,
        'collective_observer_original_call_once_and_return_preserved':True,
        'only_one_fresh_group_both_arms':True,'work_event_buffer_ready_order_mocked':True,
        'no_runtime_race_or_overlap_claim_from_mocks':True,
        'actual_source_subset_owner_lifecycle':lifecycle,
        'source_sha256':{str(p):screen.sha(p) for p in
            (Path(__file__).resolve(),screen.PROTOTYPE,Path(screen.__file__),screen.TRACE)}}
    with Path(output).open('x') as stream:json.dump(report,stream,indent=2);stream.write('\n')
    print(json.dumps({'status':report['status'],'output':str(output),'fixture_checks':len(fixtures),'GPU_calls':0}))


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    main(p.parse_args().output)
