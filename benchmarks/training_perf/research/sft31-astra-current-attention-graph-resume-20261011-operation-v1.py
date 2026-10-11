"""Default-off retained-input native/graph scheduling operation screen."""
import argparse
import ast
from copy import deepcopy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import statistics
import sys
import time
from types import SimpleNamespace

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
NEW='sft31-astra-current-attention-graph-resume-20261011-'
PREFIX='sft31-current-first-local-attention-reference-resume-20261011-'
ENTRY=Path(__file__).resolve()
PREP=HERE/(NEW+'preparation-v1.json')
BASE=HERE/'sft31-current-first-local-attention-operation-root-prep-resume-20261011-operation-v2.py'
BASE_SHA='7fdbeeabd7a8861dd9f2f59d100313689fa345aabc7c57dded13f9994ed992d9'

def module(path,name):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def require(ok,message):
    if not ok:raise ValueError(message)

require(hashlib.sha256(BASE.read_bytes()).hexdigest()==BASE_SHA,'Exact successful retained-operation entry')
base=module(BASE,'exact_retained_attention_operation')
small=base.small
ADMISSION_CHANGES=(("job['timeout_seconds']==240","job['timeout_seconds']==180"),
                   ('total + st.st_size <= 128*2**20','total + st.st_size <= 64*2**20'))
_admission=ast.get_source_segment(base._compiled,next(n for n in ast.parse(base._compiled).body if isinstance(n,ast.FunctionDef) and n.name=='admission'))
_changed=_admission
for before,after in ADMISSION_CHANGES:
    require(_changed.count(before)==1,'Exact inherited operation admission seam');_changed=_changed.replace(before,after,1)
_inverse=_changed
for before,after in reversed(ADMISSION_CHANGES):_inverse=_inverse.replace(after,before,1)
require(_inverse==_admission,'Whole inherited admission inverse; fixture/source/lease checks retained')
exec(compile(_changed,__file__+':bounded_original_operation_admission','exec'),globals())

QUALIFICATION=dict(absolute_numerical=False,training_quality=False,E2E_performance=False,gain=False,training_integration=False)

def compare(torch,actual,expected):
    finite=bool(torch.isfinite(actual).all().item() and torch.isfinite(expected).all().item())
    exact=bool(torch.equal(actual,expected))
    result=dict(finite=finite,exact=exact)
    if not exact and finite:
        difference=actual.float()-expected.float()
        norm=float(expected.float().norm().item())
        result.update(max_abs=float(difference.abs().max().item()),relative_L2=float(difference.norm().item())/max(norm,1e-30))
    return result

def timed(torch,call):
    begin,end=(torch.cuda.Event(enable_timing=True) for _ in range(2))
    host=time.perf_counter();begin.record();value=call();end.record();end.synchronize()
    row=dict(host_complete_ms=(time.perf_counter()-host)*1000,device_stream_elapsed_ms=begin.elapsed_time(end))
    del value
    return row

def fixture_inputs(torch,values,capture,layer):
    records={r['name']:r for r in capture['tensors']}
    inputs=[]
    for name in ('Q','K','V','gO'):
        key=f'layer{layer}.{name}';source=values[key];record=records[key]
        shape,stride=tuple(record['shape']),tuple(record['stride'])
        require(tuple(source.shape)==shape and len(shape)==len(stride),'Pinned original input geometry')
        extent=1
        for step,size in sorted((s,n) for s,n in zip(stride,shape) if n>1):
            require(step==extent,'Original dense nonoverlapping represented layout')
            extent*=size
        require(extent==source.numel(),'Bounded original strided input extent')
        target=torch.empty_strided(shape,stride,dtype=source.dtype,device='cuda')
        target.copy_(source)
        require(tuple(target.stride())==stride,'Original capture strides restored before both arms')
        inputs.append(target)
    return tuple(inputs)

def screen(torch,values,gf,scheduler,capture):
    native=gf.create(torch,enabled=True);graph=scheduler.create(torch,enabled=True)
    initial=scheduler.snapshot(graph.native)
    calls={'forward':0,'vjp':0};cases=[];retained=None;saved=None
    def run_graph(phase,inputs):
        result=getattr(graph,phase)(*inputs,1024);calls[phase]+=1;return result
    try:
        inputs0=fixture_inputs(torch,values,capture,0)
        graph.prepare('forward',inputs0[:3],1024);graph.prepare('vjp',inputs0,1024)
        require(scheduler.snapshot(graph.native)==initial,'Zero preparation contribution to productive counters')
        for layer in (0,1):
            inputs=inputs0 if layer==0 else fixture_inputs(torch,values,capture,layer)
            expected=(native.forward(*inputs[:3],1024),*native.vjp(*inputs,1024))
            actual=(run_graph('forward',inputs[:3]),*run_graph('vjp',inputs))
            row={'layer':layer,'native_vs_graph':{},'native_vs_captured':{}}
            for name,a,b in zip(('Y','gQ','gK','gV'),actual,expected):
                row['native_vs_graph'][name]=compare(torch,a,b)
                captured=values[f'layer{layer}.{name}'].to('cuda')
                row['native_vs_captured'][name]=compare(torch,b,captured);del captured
            require(all(v['finite'] for v in row['native_vs_graph'].values()),'Finite graph and native outputs before timing')
            if layer==0:
                retained=actual;saved=tuple(x.clone() for x in actual)
            else:
                require(all(torch.equal(a,b) for a,b in zip(retained,saved)),'First returned outputs survive changed-input graph replays')
                require(all(a.data_ptr()!=b.data_ptr() for a,b in zip(retained,actual)),'Distinct live output storage on later graph invocation')
            cases.append(row)
            del expected,actual
        timings={}
        for phase,args in (('forward',inputs0[:3]),('vjp',inputs0)):
            native_call=lambda:getattr(native,phase)(*args,1024)
            graph_call=lambda:run_graph(phase,args)
            # Both complete paths are warm. Graph cost includes input copies and
            # independent output clones; no synchronization occurs inside it.
            warm=native_call();del warm
            warm=graph_call();del warm
            torch.cuda.synchronize()
            samples={'native':[],'graph':[]}
            for index in range(7):
                order=('native','graph') if index%2==0 else ('graph','native')
                for arm in order:samples[arm].append(timed(torch,native_call if arm=='native' else graph_call))
            medians={arm:{key:statistics.median(row[key] for row in rows)
                for key in ('host_complete_ms','device_stream_elapsed_ms')} for arm,rows in samples.items()}
            timings[phase]=dict(samples=samples,medians=medians,
                host_ratio_native_over_graph=medians['native']['host_complete_ms']/medians['graph']['host_complete_ms'],
                stream_ratio_native_over_graph=medians['native']['device_stream_elapsed_ms']/medians['graph']['device_stream_elapsed_ms'])
        expected_core=SimpleNamespace(**deepcopy(initial))
        for entry in graph.entries.values():
            phase=next(k[0] for k,v in graph.entries.items() if v is entry)
            for _ in range(calls[phase]):scheduler.advance(expected_core,entry['delta'],bool(torch.utils.deterministic.fill_uninitialized_memory))
        require(scheduler.snapshot(graph.native)==scheduler.snapshot(expected_core),'Exactly one original ledger delta per successful logical call')
        result=dict(cases=cases,timing=timings,logical_calls=calls,original_capture_input_strides_restored=True,preparation=graph.preparation,
            native_graph_ledger_equal_to_logical_calls=True,graph_ledger=scheduler.snapshot(graph.native),
            actual_graph_keys=len(graph.entries),capture_math_source_changed=False,
            native_graph_exact=all(r['exact'] for case in cases for r in case['native_vs_graph'].values()),
            input_copy_and_output_clone_in_timing=True,stream_elapsed_is_not_kernel_busy_time=True,
            changing_fixture_and_live_output_ownership_passed=True,
            capture_cost_amortization_and_training_fit_unknown=True)
        graph.close()
        require(all(torch.equal(a,b) for a,b in zip(retained,saved)),'Owned outputs remain valid after graph/pool teardown')
        result.update(graph_cleanup_completed=True,output_valid_after_graph_close=True)
        return result
    finally:
        if not graph.closed:
            primary=sys.exc_info()[1]
            try:graph.close()
            except BaseException as secondary:
                if primary is None:raise
                primary.add_note('graph_cleanup: '+repr(secondary))

def run(path,digest,output):
    os.environ['NUMEXPR_NUM_THREADS']='1';os.environ['NUMEXPR_MAX_THREADS']='1'
    plan,capture=admission(path,digest,output)
    authority=small(plan['current_authority'])
    require(authority['current_owner_and_lease_check_passed'] is True
        and 0<=time.monotonic_ns()-authority['checked_monotonic_ns']<=60*10**9,'Fresh root operation authority')
    output=Path(output);output.mkdir(mode=0o700,exist_ok=False)
    report=dict(schema='sft31_current_attention_graph_operation_v1',qualification=QUALIFICATION)
    torch_object=None;prior_flags=None
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Bounded graph operation180s')))
    signal.alarm(180)
    try:
        ref=plan['capture_payload'];p=Path(ref['path']);before=p.stat();data=p.read_bytes()
        require(len(data)==ref['bytes'] and hashlib.sha256(data).hexdigest()==ref['sha256']
            and (p.stat().st_dev,p.stat().st_ino,p.stat().st_size,p.stat().st_mtime_ns)==(before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns),'Single retained payload read/hash and stable identity')
        import torch
        torch_object=torch
        require(torch.cuda.device_count()==1,'One isolated root-leased device')
        props=torch.cuda.get_device_properties(0)
        require(str(props.uuid).lower().removeprefix('gpu-')==plan['GPU_UUID'].lower().removeprefix('gpu-'),'Actual UUID')
        torch.cuda.set_per_process_memory_fraction((4*2**30)/props.total_memory,0)
        prior_flags=[torch.are_deterministic_algorithms_enabled(),torch.is_deterministic_algorithms_warn_only_enabled(),torch.backends.cuda.matmul.allow_tf32,torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction]
        torch.use_deterministic_algorithms(True,warn_only=False)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
        from safetensors.torch import load
        values=load(data);del data
        require(set(values)=={f'layer{n}.{c}' for n in (0,1) for c in ('Q','K','V','Y','gO','gQ','gK','gV')}
            and all(torch.isfinite(v).all().item() for v in values.values()),'Original16 finite retained components')
        gf=module(HERE/'sft31-current-attention-fused-pack-training-resume-20261010-candidate-v1.py','exact_current_GF_baseline')
        scheduler=module(HERE/(NEW+'candidate-v1.py'),'held_exact_GF_graph_schedule')
        report.update(screen(torch,values,gf,scheduler,capture),capture_metadata=plan['capture_metadata'],capture_payload=ref,
            retained_payload_read_passes=1,independent_payload_hash=True,GPU_UUID=plan['GPU_UUID'],GPU_name=props.name,
            interpretation='Isolated local1627 operation scheduling screen; absolute current-GF numerical, global shapes and E2E quality/performance remain held.',
            status='GRAPH_OPERATION_SCREEN_COMPLETE_ALL_QUALIFICATION_HELD')
        torch.cuda.synchronize()
        report['peak_GPU_allocated_bytes']=torch.cuda.max_memory_allocated()
        report['peak_GPU_reserved_bytes']=torch.cuda.max_memory_reserved()
        require(report['peak_GPU_allocated_bytes']<=4*2**30,'4GiB allocator cap')
        encoded=(json.dumps(report,indent=2,allow_nan=False)+'\n').encode()
        require(len(encoded)<=2**20,'Compact oneMiB report')
        with (output/'attention-operation.json').open('xb') as f:f.write(encoded)
    except BaseException as error:
        report.update(status='FAILED_GRAPH_OPERATION',primary_error=type(error).__name__+': '+str(error))
        with (output/'attention-operation-failure.json').open('x') as f:json.dump(report,f,allow_nan=False)
        raise
    finally:
        if torch_object is not None and prior_flags is not None:
            torch_object.use_deterministic_algorithms(prior_flags[0],warn_only=prior_flags[1])
            torch_object.backends.cuda.matmul.allow_tf32=prior_flags[2]
            torch_object.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=prior_flags[3]
            torch_object.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=prior_flags[4]
        signal.alarm(0)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',action='store_true');p.add_argument('--plan',type=Path);p.add_argument('--plan-sha');p.add_argument('--output',type=Path);args=p.parse_args()
    if not args.run:print('{"default_off":true,"framework_imports":0,"GPU_calls":0,"payload_bytes_read":0}')
    else:run(args.plan,args.plan_sha,args.output)
