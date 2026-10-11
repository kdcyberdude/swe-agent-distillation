"""CPU43 scalar event lifecycle/source/admission proof; no framework or data."""
import copy
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

HERE=Path(__file__).resolve().parent;PREFIX='baseline32k-large-SFT600-observer-query600-'
worker=__import__(PREFIX+'worker-v1');controller=__import__(PREFIX+'controller-v1')
builder=__import__(PREFIX+'PREP-build-v1');root=__import__(PREFIX+'root-v1')


def run():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.sched_getaffinity(0)=={43}
    resource.setrlimit(resource.RLIMIT_AS,(512*2**20,512*2**20))
    began=time.monotonic();checks=[];mutations=0
    def check(ok,message):
        if not ok:raise ValueError(message)
        checks.append(message)
    plan=builder.build(include_proof=False)
    admitted=dict(plan,default_off=False,dispatch_allowed=True,
        root_admission=dict(admitted=True,attempt_id='0'*32,review={}))
    check(worker.validate_plan(plan,admitted) is admitted,'Actual original native600 operation/admission guard')
    for field in ('operation','cost','observer'):
        for key,value in admitted[field].items():
            bad=copy.deepcopy(admitted);bad[field][key]=not value if isinstance(value,bool) else '__invalid__'
            try:worker.validate_plan(plan,bad)
            except ValueError:mutations+=1
            else:raise ValueError('Protected mutation accepted '+field+'.'+key)
    check(worker.Bridge.ingress.__code__ is worker.capacity.Bridge.ingress.__code__
        and worker.Bridge.ingress.__globals__['observer'].Observer is worker.binding.Observer,
        'Actual original common-clock ingress body resolves only new query Observer')
    check(worker.binding.Observer.group is worker.binding.frozen.Observer.group
        and worker.binding.Observer.head_checkpoint is worker.binding.frozen.Observer.head_checkpoint
        and worker.binding.frozen.large_split.__code__.co_code==worker.observer.large_split.__code__.co_code,
        'Original unit scopes/selected head hooks/useful split reused unchanged')
    bridge=worker.Bridge(admitted,HERE,0,sink=lambda *args:None)
    bound=worker.capacity.bind_run(worker.original_run,bridge,stage='full600')
    check(bound.sft600_source_inverse_verified and controller.main.sft600_source_inverse_verified,
        'Complete native run/controller source inverses')
    private=dict(zip(bound.__code__.co_freevars,(cell.cell_contents for cell in bound.__closure__)))['function']
    check(private.__globals__['_observer_stage']=='full600' and private.__globals__['rank_leases'] is worker.rank_leases,
        'Actual full600 source has original stop and new original-lease/AP route')
    for name in ('admission','queue_sources','rank_leases'):
        check(getattr(worker,name).__globals__['AP']==worker.AP and getattr(worker,name).__globals__['PREP']==worker.PREP,
            'Actual private '+name+' endpoints')
    check(root.validate_current.sft600_source_inverse_verified and root.manifest(plan)['timeout_seconds']==1300
        and root.manifest(plan)['command'][1]==str(HERE/(PREFIX+'controller-v1.py')),'Original root current gates/1300 manifest route')
    full=worker.read(root.old.FULL_PROOF)
    owners=dict(active_lab_jobs=[],gpus={rank:dict(uuid=plan['GPU_UUIDs'][rank],owners=[]) for rank in range(6)})
    queue=dict(running=[],pending=[],orphaned_jobs=[])
    free=root.old.PASSIVE_RESERVE+root.old.DIAGNOSTIC_RESERVE+root.old.HEADROOM
    root.validate_current(plan,owners,queue,full,full['after_stat'],full['boot_id'],free)
    check(True,'Actual root resource/owner/queue/stat/boot/disk guard on retained metadata facade')
    bad_owners=copy.deepcopy(owners);bad_owners['gpus'][2]['owners']=[dict(type='C')]
    bad_queue=copy.deepcopy(queue);bad_queue['pending']=['owned']
    for args in ((plan,bad_owners,queue,full,full['after_stat'],full['boot_id'],free),
        (plan,owners,bad_queue,full,full['after_stat'],full['boot_id'],free),
        (plan,owners,queue,full,full['after_stat'],'wrong_boot',free),
        (plan,owners,queue,full,full['after_stat'],full['boot_id'],free-1)):
        try:root.validate_current(*args)
        except ValueError:checks.append('Actual root current protected metadata rejection')
        else:raise ValueError('Root metadata mutation accepted')
    check(worker.capacity.finished(0,2,dict(monotonic_seconds=700),dict(monotonic_seconds=100),'full600')
        and not worker.capacity.finished(0,1,dict(monotonic_seconds=700),dict(monotonic_seconds=100),'full600')
        and not worker.capacity.finished(0,2,dict(monotonic_seconds=699.999),dict(monotonic_seconds=100),'full600'),
        'Original native>=600/repetition>=2 boundaries')
    class Event:
        counter=0
        def __init__(self,*args,**kwargs):
            Event.counter+=1;self.cuda_event=Event.counter;self.recorded=False;self.queries=0;self.actual_completion_ns=None
        def record(self,stream):self.recorded=True;self.stream=stream.cuda_stream
        def query(self):
            assert self.recorded,'Unrecorded Event queried';self.queries+=1
            if self.queries==1:return False
            self.actual_completion_ns=time.monotonic_ns();return True
    cuda=SimpleNamespace(Event=Event,current_stream=lambda:SimpleNamespace(cuda_stream=7))
    torch=SimpleNamespace(cuda=cuda)
    def make():
        return worker.binding.Observer(torch,rank=0,gpu_UUIDs=plan['GPU_UUIDs'],common_start_ns=time.monotonic_ns(),
            enabled=True,event_cap=512,record_cap=2048)
    observer=make();observer.set_update(0)
    check(observer.begin('warmup','forward',1) is None and not observer.event_refs,'Warmup unobserved without Event creation')
    observer.set_update(1);ticket=observer.begin('actual_scalar_unit','forward',17);observer.end(ticket)
    calls=[]
    result=observer.synchronize(lambda:calls.append('existing_fence') or 'original_result')
    observer.close();receipt=observer.receipt();row=receipt['records'][0]
    check(result=='original_result' and calls==['existing_fence'],'Exactly one existing fence and exact return delegation')
    check(row['completed'] and row['useful_flops']==17 and row['stream_join_verified']
        and row['start_ns_min']<=ticket['first'].actual_completion_ns<=row['start_ns_max']
        and row['end_ns_min']<=ticket['last'].actual_completion_ns<=row['end_ns_max'],
        'Actual threaded scalar NOT_READY/SUCCESS first/last envelopes')
    check(receipt['query_thread_stopped'] and len(observer.event_refs)==2 and not receipt['capture_complete'],
        'Strong recorded Event lifetime and incomplete common600 remain honest')
    observer=make();observer.set_update(1);observer.poller.stopped.set();created=Event.counter
    check(observer.begin('after_stop','forward',23) is None and Event.counter==created and observer.capture_disabled,
        'Stopped-poller entry guard prevents any further capture; native work can continue')
    observer.close()
    observer=make();observer.set_update(1);observer.record_cap=1;created=Event.counter
    check(observer.begin('overflow','backward',23) is None and Event.counter==created and observer.gap['useful_flops'] is None,
        'Record overflow fail-open unknown gap without Event creation')
    observer.close()
    observer=make();observer.set_update(1);ticket=observer.begin('missing_end','forward',9);observer.close()
    check(observer.capture_disabled and not observer.receipt()['capture_complete'] and observer.receipt()['records'][0]['completed'] is False,
        'Unqueried/missing completion fails capture without aborting native work')
    # A blocked scalar status call exercises actual bounded host join failure.
    gate=threading.Event()
    class Blocked(Event):
        def query(self):gate.wait(3);return True
    observer=make();observer.torch=SimpleNamespace(cuda=SimpleNamespace(Event=Blocked,current_stream=cuda.current_stream))
    observer.set_update(1);ticket=observer.begin('blocked_query','forward',11);time.sleep(.01);observer.close()
    check(not observer.poller_stopped and observer.capture_disabled and observer in worker.binding.OWNED_UNSTOPPED
        and observer.begin('after_unstop','backward',11) is None and len(observer.event_refs)==1,
        'Actual unstopped query failure retains handles and entry disables further capture')
    gate.set();observer.poller.thread.join(timeout=1)
    check(not observer.poller.thread.is_alive(),'Bounded scalar blocked-query proof releases thread')
    class MemoryFile:
        def __init__(self,name):self.name=name
        def is_file(self):return self.name in files
        def stat(self):return SimpleNamespace(st_size=len(json.dumps(files[self.name])))
        def read_text(self):return json.dumps(files[self.name])
    class Output:
        def __truediv__(self,name):return MemoryFile(name)
    files={};results=[]
    for rank in range(6):
        rows=[]
        for update in (1,2):
            units=[(f'large_native_layers_{layer}_{layer+3}',phase,0 if phase=='replay' else 1)
                for layer in range(0,60,4) for phase in ('forward','backward','replay')]
            units += [('large_original_selected_head_chunk',phase,2) for phase in ('forward','backward')]
            for unit,phase,flops in units:
                ordinal=len(rows)+1;start=101_000_000_000+ordinal*100_000_000
                rows.append(dict(record_id=f'{rank}:100000000000:{ordinal}',gpu=rank,unit=unit,phase=phase,
                    useful_flops=flops,completed=True,start_ns_min=start,start_ns_max=start+1_000_000,
                    end_ns_min=start+49_000_000,end_ns_max=start+50_000_000,
                    time_bounds_verified=True,stream_join_verified=True,status='complete_actual_query_envelopes',
                    event_handles=[ordinal*2,ordinal*2+1]))
        files[f'rank{rank}.SFT600-observer.json']=dict(stage='full600',run_failed=False,rank=rank,
            gpu_UUIDs=plan['GPU_UUIDs'],native_measured_updates=2,records=rows,capture_disabled=False,
            capture_complete=True,observed_end_ns=700_000_000_000,
            query_policy=worker.binding.POLICY,query_thread_stopped=True,actual_event_completion_bounds=True,
            ingress=dict(attempt_id=admitted['root_admission']['attempt_id'],common_start_ns=100_000_000_000,
                common_start_UTC_ns=1_000_000_000))
        files[f'rank{rank}.result.json']=dict(optimizer_steps=2,raw_gathers=360,all220_LoRA_gradients=True,
            cleanup_complete=True,arithmetic=dict(useful_model_training_flops_estimate=34))
        results.append(dict(rows=[{},dict(optimizer_step=1,target_tokens=7),dict(optimizer_step=2,target_tokens=7)]))
    original_read=controller.worker.read;controller.worker.read=lambda path:files[path.name]
    try:
        scalar=controller.validate_observer_outputs(Output(),results,admitted)
        check(scalar['complete600_capture'] and len(scalar['windows'])==10 and scalar['qualified'] is False
            and scalar['whole']['full_six_hardware']['useful_FLOPs_lower']==408
            and scalar['whole']['full_six_hardware']['useful_FLOPs_upper']==408,
            'Actual new controller/shared reader all6 useful conservation, replay0 and600 scalar scope')
        row=files['rank0.SFT600-observer.json']['records'][-1]
        row.update(start_ns_min=159_900_000_000,start_ns_max=159_901_000_000,
            end_ns_min=160_099_000_000,end_ns_max=160_100_000_000)
        scalar=controller.validate_observer_outputs(Output(),results,admitted)
        check(scalar['windows'][0]['full_six_hardware']['useful_FLOPs_lower']
            <scalar['windows'][0]['full_six_hardware']['useful_FLOPs_upper'],
            'Actual straddling unit retains bounds; no uniform minute interpolation')
        value=files['rank2.SFT600-observer.json'];value['capture_complete']=False;value['capture_disabled']=True
        value['observed_end_ns']=699_999_999_999;value['records']=value['records'][:2]
        scalar=controller.validate_observer_outputs(Output(),results,admitted)
        check(not scalar['complete600_capture'] and scalar['whole']['full_six_hardware']['MFU_pct'] is None
            and all(w['full_six_hardware']['useful_FLOPs_upper'] is None for w in scalar['windows']),
            'Capture failure/commonEnd gap preserves native success and unknown minute/whole upper')
        value['query_thread_stopped']=False;value['capture_complete']=True
        try:controller.validate_observer_outputs(Output(),results,admitted)
        except ValueError:checks.append('Actual controller rejects complete capture with unstopped thread')
        else:raise ValueError('Unstopped complete capture accepted')
    finally:controller.worker.read=original_read
    for path in (worker.ENTRY,HERE/(PREFIX+'controller-v1.py'),HERE/(PREFIX+'root-v1.py'),HERE/(PREFIX+'binding-v1.py')):
        result=subprocess.run([sys.executable,'-B',str(path)],capture_output=True,text=True,timeout=10)
        check(result.returncode==0 and json.loads(result.stdout)['default_off'],'Actual default-off '+path.name)
    check(not any(n in sys.modules for n in ('torch','transformers','numpy','triton','pynvml')),
        'Proof imports no framework/hardware API or authority')
    paths=[HERE/(PREFIX+n+'-v1.py') for n in builder.SOURCE_NAMES]
    proof=dict(schema='baseline32k_large_SFT600_query600_CPUproof_v1',passed=True,checks=checks,check_count=len(checks),
        protected_mutations=mutations,elapsed_seconds=time.monotonic()-began,CPU=43,
        peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,GPU_calls=0,framework_imports=0,
        AP_or_dispatch=False,model_or_data_payload_reads=False,actual_GPU_or_all6_progress_or_overhead_qualified=False,
        source_sha256={str(p):worker.sha(p) for p in paths},native_arithmetic_or_quality_changed=False,
        scalar_Event_objects_are_not_CUDA=True,held=True)
    proofpath=HERE/(PREFIX+'CPUproof-v1.json');worker.write(proofpath,proof);worker.write(worker.PREP,builder.build())
    print(json.dumps(dict(passed=True,checks=len(checks),protected_mutations=mutations,seconds=proof['elapsed_seconds'],
        proof_sha256=worker.sha(proofpath),PREP_sha256=worker.sha(worker.PREP))))


if __name__=='__main__':run()
