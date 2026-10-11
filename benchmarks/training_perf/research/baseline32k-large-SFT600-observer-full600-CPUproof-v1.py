"""CPU43/stdlib-only held full600 source and scalar-reader integration proof."""
import contextlib
import copy
import hashlib
import io
import json
from pathlib import Path
import resource
import subprocess
import sys
import time
from types import SimpleNamespace
resource.setrlimit(resource.RLIMIT_AS, (512*2**20,512*2**20))
HERE = Path(__file__).resolve().parent
PREFIX = 'baseline32k-large-SFT600-observer-full600-'
BEGAN = time.monotonic(); CHECKS=[]
worker = __import__(PREFIX+'worker-v1')
controller = __import__(PREFIX+'controller-v1')
builder = __import__(PREFIX+'PREP-build-v1')


def check(value,message):
    assert value,message
    CHECKS.append(message)


def rejects(function,message):
    try:
        function()
    except ValueError:
        CHECKS.append(message)
    else:
        raise AssertionError(message)


prep=builder.build(); worker.PREP.write_text(json.dumps(prep,separators=(',',':'),allow_nan=False)+'\n')
plan=copy.deepcopy(prep);plan.update(default_off=False,dispatch_allowed=True,root_admission=dict(
    admitted=True,attempt_id='0123456789abcdef0123456789abcdef',review=dict(path='CPU_metadata_only',sha256='a'*64)))
check(worker.validate_plan(prep,plan) is plan,'Actual original native600 operation/admission guard retained')
mutations=0
for field in ('operation','cost','observer'):
    for key,value in plan[field].items():
        bad=copy.deepcopy(plan);bad[field][key]=not value if isinstance(value,bool) else '__MUTATED__'
        rejects(lambda bad=bad:worker.validate_plan(prep,bad),'Protected '+field+'.'+key+' mutation rejects');mutations+=1
for name in ('admission','queue_sources','rank_leases'):
    function=getattr(worker,name)
    check(function.__globals__['AP']==worker.AP and function.__globals__['PREP']==worker.PREP
          and function.__globals__['ENTRY']==worker.ENTRY,'Actual private full600 '+name+' route')
check(worker.Bridge.ingress is worker.capacity.Bridge.ingress
      and worker.Bridge.head_checkpoint is worker.capacity.Bridge.head_checkpoint
      and worker.Bridge.group is worker.capacity.Bridge.group,
      'Frozen actual post-warmup ingress/group/head methods reused unchanged')
bridge=worker.Bridge(plan,HERE,0,sink=lambda *args:None)
bound=worker.capacity.bind_run(worker.original_run,bridge,stage=worker.STAGE)
check(bound.sft600_source_inverse_verified and controller.main.sft600_source_inverse_verified,
      'Complete actual native worker/controller source inverses retained')
private=dict(zip(bound.__code__.co_freevars,(cell.cell_contents for cell in bound.__closure__)))['function']
check(private.__globals__['_observer_stage']=='full600' and private.__globals__['rank_leases'] is worker.rank_leases,
      'Actual compiled full600 run keeps explicit original stop branch and new lease route')
start=dict(monotonic_seconds=100.);stop=dict(monotonic_seconds=700.)
check(worker.capacity.finished(0,2,stop,start,'full600')
      and not worker.capacity.finished(0,1,stop,start,'full600')
      and not worker.capacity.finished(1,2,stop,start,'full600')
      and not worker.capacity.finished(0,2,dict(monotonic_seconds=699.999),start,'full600'),
      'Actual native stop predicates preserve rank0/repetition>=2/elapsed>=600 boundaries')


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
            ordinal=len(rows)+1
            rows.append(dict(record_id=f'{rank}:{update}:{ordinal}',gpu=rank,unit=unit,phase=phase,
                useful_flops=flops,completed=True,start_ns_min=101_000_000_000+ordinal*100_000_000,
                end_ns_max=101_050_000_000+ordinal*100_000_000,
                time_bounds_verified=True,stream_join_verified=True))
    files[f'rank{rank}.SFT600-observer.json']=dict(stage=worker.STAGE,run_failed=False,rank=rank,
        gpu_UUIDs=plan['GPU_UUIDs'],native_measured_updates=2,records=rows,capture_disabled=False,
        capture_complete=True,observed_end_ns=700_000_000_000,
        ingress=dict(attempt_id=plan['root_admission']['attempt_id'],common_start_ns=100_000_000_000,
                     common_start_UTC_ns=1_000_000_000))
    files[f'rank{rank}.result.json']=dict(optimizer_steps=2,raw_gathers=360,all220_LoRA_gradients=True,
        cleanup_complete=True,arithmetic=dict(useful_model_training_flops_estimate=34))
    results.append(dict(rows=[{},dict(optimizer_step=1,target_tokens=7),dict(optimizer_step=2,target_tokens=7)]))
original_read=controller.worker.read
controller.worker.read=lambda path:files[path.name]
try:
    result=controller.validate_observer_outputs(Output(),results,plan)
    check(result['complete600_capture'] and len(result['windows'])==10
          and result['whole']['full_six_hardware']['useful_FLOPs_lower']==408
          and result['whole']['full_six_hardware']['useful_FLOPs_upper']==408
          and result['full_six_peak_TFLOPS']==1124.1 and result['qualified'] is False
          and result['executed_known_matrix_FLOPs'] is None,
          'Actual shared reader joins all6 scalar FW/VJP/replay0 and original useful totals')
    value=files['rank2.SFT600-observer.json'];value['capture_complete']=False;value['observed_end_ns']=699_999_999_999
    result=controller.validate_observer_outputs(Output(),results,plan)
    check(not result['complete600_capture'] and result['whole']['full_six_hardware']['MFU_pct'] is None
          and result['whole']['full_six_hardware']['useful_FLOPs_upper'] is None
          and all(window['full_six_hardware']['useful_FLOPs_upper'] is None for window in result['windows']),
          'Uncovered actual commonEnd keeps shared600/all10 point and upper metrics unknown')
    value['capture_disabled']=True;value['records']=value['records'][:2]
    result=controller.validate_observer_outputs(Output(),results,plan)
    check(not result['complete600_capture'] and result['whole']['full_six_hardware']['useful_FLOPs_upper'] is None,
          'Bounded capture overflow preserves native success and honest unknown work')
    value['ingress']['common_start_ns']+=1
    rejects(lambda:controller.validate_observer_outputs(Output(),results,plan),'Actual controller rejects divergent common clock')
    value['ingress']['common_start_ns']-=1;files['rank2.result.json']['raw_gathers']=240
    rejects(lambda:controller.validate_observer_outputs(Output(),results,plan),'Actual controller rejects missing native measured pass gathers')
finally:
    controller.worker.read=original_read
for function in (worker.main,controller.main):
    argv=sys.argv;sys.argv=['CPU_default_off']
    try:
        with contextlib.redirect_stdout(io.StringIO()) as output:function()
        check(json.loads(output.getvalue())['default_off'] is True,'Actual full600 entry default-off before admission/framework')
    finally:sys.argv=argv
for tail in ('worker-v1.py','controller-v1.py'):
    result=subprocess.run([sys.executable,'-B',str(HERE/(PREFIX+tail)),'--help'],capture_output=True,text=True,timeout=10)
    check(result.returncode==0,'Actual full600 help exits without framework: '+tail)
check(not any(name.split('.')[0] in ('torch','transformers','numpy','pynvml') for name in sys.modules),
      'Entire source/scalar reader proof imports no framework/NVML')
pins={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in
      [HERE/(PREFIX+tail) for tail in ('worker-v1.py','controller-v1.py','PREP-build-v1.py','CPUproof-v1.py','PREP-v1.json')]}
elapsed=time.monotonic()-BEGAN;check(elapsed<120,'CPU43 source proof120s bound')
receipt=dict(schema='baseline32k_large_SFT600_observer_full600_CPUproof_v1',passed=True,checks=CHECKS,
    protected_mutations=mutations,source_sha256=pins,cpu=43,elapsed_seconds=elapsed,
    peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,framework_imports=0,GPU_calls=0,
    AP_or_dispatch=False,model_or_input_payload_reads=False,actual_scalar_reader_guards_exercised=True,
    actual_native_tensor_forward_backward=False,held_PREP=True,conditional_on_actual_capacity_pass=True,
    numerical_qualified=False,performance_overhead_qualified=False,ten_minute_qualified=False,
    unknowns=['Actual capacity result and root coverage/overhead decision','Actual PrefixStore/CUDA event/counter600 coverage',
              'Native repeated Adam trajectory, allocator/time budget and numerical/training quality'])
OUT=HERE/(PREFIX+'CPUproof-v1.json');OUT.write_text(json.dumps(receipt,separators=(',',':'),allow_nan=False)+'\n')
print(json.dumps(dict(passed=True,checks=len(CHECKS),protected_mutations=mutations,elapsed_seconds=elapsed,
    PREP_sha256=hashlib.sha256(worker.PREP.read_bytes()).hexdigest(),proof_sha256=hashlib.sha256(OUT.read_bytes()).hexdigest())))
