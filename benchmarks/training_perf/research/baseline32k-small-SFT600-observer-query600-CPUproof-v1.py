"""CPU43 source inverses/admission and scalar hooks/store/reader; no framework."""
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import threading
import time
from types import FunctionType, SimpleNamespace

PREFIX='baseline32k-small-SFT600-observer-query600-'
worker=__import__(PREFIX+'worker-v1');controller=__import__(PREFIX+'controller-v1')
builder=__import__(PREFIX+'PREP-build-v1')


def main():
    worker.require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.sched_getaffinity(0) == {43}, 'CPU43/noCUDA')
    worker.require(os.environ.get('MALLOC_ARENA_MAX') == '1', 'Bound CPU-only six-thread Store facades to one malloc arena')
    resource.setrlimit(resource.RLIMIT_AS,(512*2**20,512*2**20));began=time.monotonic();checks=[]
    def check(value, message):worker.require(value, message);checks.append(message)
    prep=builder.build(include_proof=False);plan=copy.deepcopy(prep)
    plan.update(default_off=False,dispatch_allowed=True,root_admission=dict(admitted=True,attempt_id='0'*32,review={}))
    check(prep['operation'] == worker.read(worker.origin.PREP)['operation'] and prep['cost'] == worker.read(worker.origin.PREP)['cost'],
        'Original smallSDPA/frozenMLP1024/32K operation and800/830 resource unchanged')
    check(worker.admission.__code__ is worker.origin.admission.__code__
        and worker.admission.__globals__['PREP'] == worker.PREP and worker.admission.__globals__['AP'] == worker.AP,
        'Original admission body in new private endpoints')
    for name in ('queue_sources','rank_leases','review_sources'):
        check(getattr(worker.guard,name).__globals__['AP'] == worker.AP
            and getattr(worker.guard,name).__globals__['ENTRY'] == worker.ENTRY, 'Original private '+name+' route')
    # Actual inherited admission guard, with owned metadata references; no AP file.
    with tempfile.TemporaryDirectory(prefix='.small-query600-CPU-',dir=worker.HERE) as directory:
        directory=Path(directory);review=directory/'review.json'
        review.write_text(json.dumps(dict(additional_source_sha256={str(worker.ENTRY):worker.sha(worker.ENTRY)})))
        plan['root_admission']['review']=dict(path=str(review),sha256=worker.sha(review))
        def read(path):return prep if Path(path) == worker.PREP else plan if Path(path) == worker.AP else worker.read(path)
        admit=FunctionType(worker.admission.__code__,dict(worker.admission.__globals__,read=read),'admission')
        check(admit(worker.AP) is plan,'Actual original admission+Python endpoint/hash guard on scalar plan facade')
        mutations=0
        for field in ('operation','observer','cost'):
            for key in plan[field]:
                original=plan[field][key];plan[field][key]='MUTATED'
                try:admit(worker.AP)
                except ValueError:mutations+=1
                else:raise AssertionError('Accepted protected '+field+'.'+key)
                finally:plan[field][key]=original
        check(not worker.AP.exists(),'No actual AP minted by proof')
    spec=importlib.util.spec_from_file_location('small_query_native_source_only',worker.NATIVE)
    sys.path[:0]=[str(worker.HERE.parent),str(worker.ROOT/'benchmarks')]
    native=importlib.util.module_from_spec(spec);spec.loader.exec_module(native)
    dummy=SimpleNamespace(close=lambda **kwargs:None)
    bound=worker.bind_native(native.main,dummy)
    check(bound.sft600_source_inverse_verified and controller.main.sft600_source_inverse_verified
        and worker.Bridge.ingress.sft600_source_inverse_verified,'Complete native-main/controller/common-store source inverses')
    private=next(c.cell_contents for c in bound.__closure__ if isinstance(c.cell_contents,FunctionType)
        and c.cell_contents.__name__ == 'main')
    import inspect
    source=inspect.getsource(native.main)
    check("stop['monotonic_seconds'] - measured_loop_start['monotonic_seconds'] >= args.minimum_training_seconds" in source
        and 'Baseline ended before600 productive seconds' in source and private.__globals__['_sft600'] is dummy,
        'Original actual native>=600 stop/Adam/data body retained')
    check(worker.query.Observer.small_forward is worker.query.frozen.Observer.small_forward
        and worker.query.Observer.small_backward is worker.query.frozen.Observer.small_backward
        and worker.query.Observer.install_small is worker.query.frozen.Observer.install_small,
        'Frozen actual initial Linear flag/attention split and wholeVJP units reused')

    class Handle:
        def __init__(self, hooks, callback):self.hooks,self.callback=hooks,callback
        def remove(self):self.hooks.remove(self.callback)
    class Linear:
        in_features=3;out_features=4;weight=SimpleNamespace(requires_grad=False)
        def __init__(self):self.hooks=[]
        def register_forward_hook(self, callback):self.hooks.append(callback);return Handle(self.hooks,callback)
    class Event:
        counter=0
        def __init__(self,**kwargs):Event.counter+=1;self.cuda_event=Event.counter;self.recorded=False;self.queries=0
        def record(self,stream):self.recorded=True
        def query(self):
            worker.require(self.recorded,'Publish only after actual record returned');self.queries+=1
            return self.queries>1
    torch=SimpleNamespace(nn=SimpleNamespace(Linear=Linear),cuda=SimpleNamespace(Event=Event,
        current_stream=lambda:SimpleNamespace(cuda_stream=7)))
    condition=threading.Condition();store={}
    class PrefixStore:
        def __init__(self,prefix,existing):self.prefix=prefix;worker.require(existing is store,'Original default Store object')
        def set(self,key,value):
            with condition:store[self.prefix+key]=value;condition.notify_all()
        def get(self,key):return store[self.prefix+key]
        def wait(self,keys,timeout):
            deadline=time.monotonic()+min(timeout.total_seconds(),2)
            with condition:
                while not all(self.prefix+key in store for key in keys):
                    worker.require(time.monotonic()<deadline,'Bounded scalar hostStore ACK');condition.wait(.001)
    bridges=[];modules=[];receipts=[]
    for rank in range(6):
        bridge=worker.Bridge(plan,'CPU-output',rank,sink=lambda path,value:receipts.append(value))
        linear=Linear();policy=SimpleNamespace(modules=lambda linear=linear:[linear])
        bridge.attach(torch);bridge.install_small(torch,policy,lambda:'forward');bridge.set_update(0)
        check(not linear.hooks and bridge.small_forward(2,None,[]) is not None and Event.counter == 0,
            'Warmup has no observer/events/hooks '+str(rank))
        bridge.set_update(1);bridges.append(bridge);modules.append(linear)
    errors=[]
    def ingress(bridge):
        try:bridge.ingress(SimpleNamespace(PrefixStore=PrefixStore),store,dict(monotonic_seconds=time.monotonic()))
        except BaseException as error:errors.append(error)
    threads=[threading.Thread(target=ingress,args=(bridge,)) for bridge in bridges]
    for thread in threads:thread.start()
    for thread in threads:thread.join(timeout=3)
    check(not errors and not any(thread.is_alive() for thread in threads)
        and len({bridge.inner.common_start_ns for bridge in bridges}) == 1
        and len(store) == 7 and all(len(module.hooks) == 1 for module in modules),
        'Actual shared PrefixStore ingress/all6 ACK at measured seam; hooks only after ingress')
    bridge=bridges[0];linear=modules[0];config=SimpleNamespace(layer_types=['full_attention'],num_attention_heads=2,sliding_window=2)
    x=SimpleNamespace(numel=lambda:6,requires_grad=True)
    with bridge.small_forward(2,config,[4]):check(linear.hooks[0](linear,(x,),None) is None,'Original forward hook returnsNone')
    with bridge.small_backward():pass
    fence=[];check(bridge.synchronize(lambda:fence.append('original') or 17) == 17 and fence == ['original'],
        'Exactly one original device-fence callback and original return')
    for bridge in bridges:bridge.close()
    records=receipts[0]['records'] if receipts[0]['rank'] == 0 else next(value['records'] for value in receipts if value['rank'] == 0)
    check(len(records) == 2 and sum(row['useful_flops'] for row in records) == 336
        and {row['phase'] for row in records} == {'forward','backward'} and all(row['completed'] for row in records),
        'Actual scalar Linear flags+attention split counted once, no replay credit')
    check(all(not module.hooks for module in modules) and all(bridge.inner.poller_stopped for bridge in bridges),
        'Original hook removal and actual CPU query-thread closure')
    check(all(not value['capture_complete'] for value in receipts),'Short scalar capture never claims600 completion')
    bridges[0].inner.capture_disabled=True;created=Event.counter
    with bridges[0].small_forward(2,config,[4]):pass
    with bridges[0].small_backward():pass
    check(Event.counter == created and not bridges[0].inner.small_active,'Capture failure stops further event/count work')

    # Exercise the real small controller/shared reader with two scalar updates.
    with tempfile.TemporaryDirectory(prefix='small-query600-reader-') as directory:
        output=Path(directory);results=[];native_rows=[]
        for rank in range(6):
            rows=[dict(optimizer_step=index,start_monotonic_seconds=100+index,stop_monotonic_seconds=701)
                for index in range(3)]
            results.append(dict(rows=rows));native_rows.append(dict(rank=rank,rows=rows,
                arithmetic=dict(useful_model_training_flops_estimate=34)))
            events=[]
            for ordinal in range(1,5):
                forward=ordinal%2 == 1
                events.append(dict(record_id=f'{rank}:100000000000:{ordinal}',gpu=rank,rank=rank,
                    unit='small_complete_body_and_original_head' if forward else 'small_complete_loss_backward',
                    phase='forward' if forward else 'backward',useful_flops=20 if forward else 14,
                    start_ns_min=101_000_000_000+ordinal*1_000_000_000,start_ns_max=101_001_000_000+ordinal*1_000_000_000,
                    end_ns_min=101_999_000_000+ordinal*1_000_000_000,end_ns_max=102_000_000_000+ordinal*1_000_000_000,
                    completed=True,stream_join_verified=True,time_bounds_verified=True,
                    status='complete_actual_query_envelopes',event_handles=[ordinal*2,ordinal*2+1]))
            value=dict(stage='full600',rank=rank,run_failed=False,gpu_UUIDs=plan['GPU_UUIDs'],query_policy=worker.query.POLICY,
                actual_event_completion_bounds=True,query_thread_stopped=True,capture_complete=True,capture_disabled=False,
                native_measured_updates=2,observed_end_ns=701_000_000_000,records=events,
                ingress=dict(attempt_id='0'*32,common_start_ns=100_000_000_000,common_start_UTC_ns=1_700_000_000_000_000_000))
            (output/f'rank{rank}.SFT600-observer.json').write_text(json.dumps(value))
        (output/'result.json').write_text(json.dumps(dict(model='e2b',trajectory=True,activation_storage='gpu',uuids=plan['GPU_UUIDs'],
            inputs_sha256=plan['source_sha256'][plan['inputs']],per_rank=native_rows)))
        result=controller.validate_observer_outputs(output,results,plan)
        check(result['complete600_capture'] and result['whole']['full_six_hardware']['useful_FLOPs_lower'] == 408
            and len(result['windows']) == 10 and result['qualified'] is False,'Actual shared all6/10window useful conservation, qualification held')
        path=output/'rank0.SFT600-observer.json';value=json.loads(path.read_text());value['capture_complete']=False
        value['capture_disabled']=True;value['observed_end_ns']=699_999_000_000;path.write_text(json.dumps(value))
        result=controller.validate_observer_outputs(output,results,plan)
        check(result['whole']['full_six_hardware']['MFU_pct'] is None
            and all(row['full_six_hardware']['useful_FLOPs_upper'] is None for row in result['windows']),
            'Capture/commonEnd failure keeps all minute/whole upper unknown')
    for suffix in ('worker-v1.py','controller-v1.py'):
        result=subprocess.run([sys.executable,'-B',str(worker.HERE/(PREFIX+suffix))],capture_output=True,text=True,timeout=5)
        check(result.returncode == 0 and json.loads(result.stdout)['default_off'],'Actual defaultoff '+suffix)
    check(not any(name in sys.modules for name in ('torch','transformers','triton','numpy','pynvml')),'No framework/API import')
    files=[worker.HERE/(PREFIX+name+'-v1.py') for name in ('worker','controller','PREP-build','CPUproof')]
    proof=dict(schema='baseline32k_small_SFT600_query600_CPUproof_v1',passed=True,checks=checks,check_count=len(checks),
        protected_mutations=mutations,seconds=time.monotonic()-began,CPU=43,GPU_calls=0,framework_imports=0,
        AP_or_dispatch=False,model_or_data_payload_reads=False,scalar_Store_Event_Linear_objects_are_not_actual_GPU_model=True,
        CPU_facade_malloc_arena_max=1,
        actual_all6_training_or_overhead_or_quality_qualified=False,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        source_sha256={str(path):worker.sha(path) for path in files},held=True)
    worker.write(worker.HERE/(PREFIX+'CPUproof-v1.json'),proof);worker.write(worker.PREP,builder.build())
    print(json.dumps(dict(passed=True,checks=len(checks),mutations=mutations,seconds=proof['seconds'],
        proof_sha256=worker.sha(worker.HERE/(PREFIX+'CPUproof-v1.json')),PREP_sha256=worker.sha(worker.PREP))))


if __name__ == '__main__':main()
