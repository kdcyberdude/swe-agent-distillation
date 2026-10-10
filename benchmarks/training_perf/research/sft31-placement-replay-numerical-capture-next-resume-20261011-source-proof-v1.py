"""Bounded stdlib source/factory and tiny RAM capture controls; never a GPU run."""
import ast
from copy import deepcopy
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import resource
import sys
import tempfile
import time
from types import SimpleNamespace as NS, ModuleType

HERE = Path(__file__).resolve().parent
PREFIX = 'sft31-placement-replay-numerical-capture-next-resume-20261011-'
SOURCE_LIMIT = 32 * 2**20

def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def rejected(callback):
    try:
        callback()
    except (ValueError, AssertionError):
        return
    raise AssertionError('Expected fail-closed control')

class Device:
    type = 'cuda'
    def __str__(self): return 'cuda:0'

class Grad:
    serial = 0
    def __init__(self, value, cloned=False):
        Grad.serial += 1
        self.value, self.pointer = value, Grad.serial
        self.dtype, self.device, self.shape = 'torch.bfloat16', DEVICE, (1, 2)
        self._version, self.is_sparse = 0, False
    def numel(self): return 2
    def element_size(self): return 2
    def stride(self): return (2, 1)
    def storage_offset(self): return 0
    def data_ptr(self): return self.pointer
    def is_floating_point(self): return True
    def detach(self): return self
    def clone(self, **kwargs): return Grad(self.value, True)
    def contiguous(self): return self
    def cpu(self):
        assert CLOCK['quiescent'], 'No new productive CPU tensor staging'
        return self

class Event:
    def record(self, stream): pass
    def query(self): return CLOCK['quiescent']

class Parameter: pass
DEVICE = Device()
CLOCK = {'quiescent': False}

def capture_controls(component):
    torch = NS(preserve_format='preserve', __version__='RAM-only', version=NS(cuda='RAM-only'),
        cuda=NS(Event=Event, current_stream=lambda device: 'RAM-stream',
                synchronize=lambda device: CLOCK.update(quiescent=True), nccl=NS(version=lambda: (0, 0, 0))))
    dist = NS(get_process_group_ranks=lambda group: list(range(6)), get_backend=lambda group: 'RAM-nccl', barrier=lambda: None)
    params = [Parameter() for _ in range(220)]
    names = [f'layer{i}.lora_A' for i in range(220)]
    fsdp = [NS(sharded_param=p, fsdp_placement=NS(dim=0), sharded_size=(1, 2),
               contiguous_sharded_stride=(2, 1)) for p in params]
    grads = [Grad(i) for i in range(220)]
    plan = {'original_corpus': {'batches': [{'sha256':'a'*64, 'global_target_tokens':417}]}}
    cap = component.Capture('control', plan, Path('/RAM-only'), {'example_id':'synthetic-only'})
    cap.names, cap.parameters = names, {id(p):n for p,n in zip(params,names)}
    cap.torch, cap.dist = torch, dist
    cap.runtime = NS(completed_updates=0, done=False, device=DEVICE, rank=0)
    rs = NS(size=lambda:6)
    args = (fsdp, grads, rs, None, 'torch.bfloat16', 'torch.bfloat16', DEVICE,
            None, False, None, None, 'AVG', 'SUM', True, None)
    cap.incoming(*args)
    assert not cap.values, 'Warm gradients are never captured'
    cap.marker(1,0,'a'*64,'b'*64,417)
    rejected(lambda:cap.marker(1,0,'a'*64,'c'*64,417))
    original = [(g.value,g.pointer,g._version) for g in grads]
    cap.incoming(*args)
    assert len(cap.values)==len(cap.records)==220 and len(cap.events)==1
    assert [(g.value,g.pointer,g._version) for g in grads] == original and len(grads)==220
    assert all(cap.values[n].value == g.value and cap.values[n].data_ptr()!=g.data_ptr() for n,g in zip(names,grads))
    rejected(lambda:cap.incoming(*args))
    bad = component.Capture('control',plan,Path('/RAM-only'),{})
    bad.names,bad.parameters,bad.torch,bad.dist,bad.runtime = cap.names,cap.parameters,torch,dist,cap.runtime
    bad.marker(1,0,'a'*64,'b'*64,417)
    bad.bytes=component.CAP
    rejected(lambda:bad.incoming(*args))
    assert not bad.values
    bad.bytes=0
    bad.dist=NS(get_process_group_ranks=lambda group:[1,0,2,3,4,5],get_backend=lambda group:'RAM-nccl')
    rejected(lambda:bad.incoming(*args))
    assert not bad.values
    cap.runtime.done,cap.runtime.completed_updates = True,1
    optimizer=NS(state={p:{'step':NS(item=lambda:1)} for p in params})
    package, sub = ModuleType('safetensors'), ModuleType('safetensors.torch')
    sub.save_file=lambda values,path:Path(path).write_bytes(b'RAM-only9')
    old={n:sys.modules.get(n) for n in ('safetensors','safetensors.torch')}
    try:
        sys.modules.update({'safetensors':package,'safetensors.torch':sub})
        with tempfile.TemporaryDirectory(prefix='sft31-capture-declared-proof-') as folder:
            cap.output=Path(folder)
            saved_cap=component.CAP
            component.CAP=8
            try:
                rejected(lambda:cap.export(params,names,optimizer,cap.output,0))
            finally:component.CAP=saved_cap
            assert len(cap.values)==220 and cap.events and not cap.exported
            assert (cap.output/'rank0.pre-reduction.safetensors.tmp').exists()
            assert not (cap.output/'rank0.pre-reduction.safetensors').exists()
    finally:
        for name,value in old.items():
            if value is None:sys.modules.pop(name,None)
            else:sys.modules[name]=value
    original_callback=lambda:None
    installed_callback=lambda:None
    cap.caller=NS(foreach_reduce=installed_callback)
    cap.original_reduce,cap.installed_reduce=original_callback,installed_callback
    cap.restore()
    assert cap.caller.foreach_reduce is original_callback
    return 5

def factory_controls(worker,prep):
    tensors={}
    for arm in ('control','candidate'):
        base=worker.provider(prep,arm)
        plan=json.loads(Path(prep['arms'][arm]['AP']['path']).read_text())
        route=worker.build_route(arm,plan,plan,base,HERE/'declared-never-run-numerical-proof',prep)
        raw=Path(plan['selected_worker_snapshot']).read_text()
        body=route.namespace['training_source'](raw,'candidate')
        assert hashlib.sha256(body.encode()).hexdigest()==prep['arms'][arm]['capture_tensor_sha256']
        original=body.replace(worker.EXPORT_AFTER,worker.EXPORT_BEFORE,1)
        assert hashlib.sha256(original.encode()).hexdigest()==prep['arms'][arm]['tensor_sha256']
        assert route.namespace['__file__']==str(worker.ENTRY) and route.namespace['AP']==worker.APS[arm]
        assert route.namespace['queued_leases'].__globals__ is route.namespace
        assert route.namespace['raw_training_ready'].__name__=='ready_capture'
        for name,target,source in (
            ('raw_outer_source','globals_',inspect.getsource(route.route.worker.original.run)),
            ('route_main_source','namespace',inspect.getsource(route.route.worker.original.load_prior().main))):
            changed=route.namespace[name](source)
            assert target+'.update(_numerical_capture=_numerical_capture)' in changed
            if arm=='candidate':
                assert '_placement_route' in changed and '_gate_up_cache_marker' in changed and '_gate_up_cache_terminal' in changed
        runtime=route.runtime
        runtime.rank,runtime.device=0,DEVICE
        runtime.started,runtime.start_ns,runtime.start_utc_ns=True,time.perf_counter_ns(),time.time_ns()
        runtime.start_boundary={'root_monotonic_ns':runtime.start_ns}
        def broadcast(values):
            runtime.control_broadcasts+=1
            return values
        runtime.broadcast=broadcast
        runtime.control_broadcasts=1
        batch=plan['original_corpus']['batches'][0]
        row=dict(optimizer_step=1,repetition=1,batch_index=0,profiled=False,batch_sha256=batch['sha256'],
            global_input_tokens=batch['global_input_tokens'],global_target_tokens=batch['global_target_tokens'],
            useful_model_training_flops_estimate=1.0)
        if arm=='candidate':row['placement_witness']=base._placement.witness(base._placement.prior.load_policy(),0,0)
        runtime.marker(1,0,batch['sha256'],'b'*64,batch['global_target_tokens'])
        runtime.complete(1,row)
        assert runtime.done and runtime.completed_updates==1 and runtime.control_broadcasts==2
        rejected(lambda:runtime.complete(2,{**row,'repetition':2,'optimizer_step':2,'batch_index':1}))
        runtime.power=NS(interval=lambda start,end:dict(joules=None))
        report=runtime.report()
        gathered=[{'sustained':deepcopy(report),'rows':[{},deepcopy(runtime.rows[0])]} for _ in range(6)]
        result={'measured_loop':{'original_legacy':True}}
        runtime.account(gathered,result,1124100000000000)
        assert result['measured_loop']['updates']==1 and result['measured_loop']['profiling_diagnostic']
        assert result['measured_loop']['throughput_comparable'] is False and result['capture_timing_excluded_from_performance']
        tensors[arm]=hashlib.sha256(body.encode()).hexdigest()
    return tensors

def main():
    assert os.sched_getaffinity(0)=={44} and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    assert all(os.environ.get(name)=='1' for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'))
    resource.setrlimit(resource.RLIMIT_AS,(2**30,2**30))
    sys.dont_write_bytecode=True
    sys.pycache_prefix='/tmp/sft31-numerical-capture-source-only-no-bytecode'
    began=time.monotonic()
    reads={'bytes':0,'calls':0}
    def audit(event,args):
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
            path=Path(os.fsdecode(args[0]))
            mode=args[1]
            if isinstance(mode,str) and not any(v in mode for v in ('w','a','x','+')) and path.is_file():
                if path.suffix in ('.so','.safetensors','.trace','.bin') or 'model' in path.parts:
                    raise AssertionError('No payload/framework reads '+str(path))
                size=path.stat().st_size
                assert size<=16*2**20 and reads['bytes']+size<=SOURCE_LIMIT
                reads['bytes']+=size;reads['calls']+=1
    sys.addaudithook(audit)
    worker=load(HERE/(PREFIX+'worker-v1.py'),'actual_numerical_capture_worker')
    component=load(HERE/(PREFIX+'capture-v1.py'),'actual_numerical_capture_component')
    prep=json.loads((HERE/(PREFIX+'preparation-v1.json')).read_text())
    saved_argv=sys.argv
    try:
        sys.argv=[str(worker.ENTRY)]
        physical_source=worker.ENTRY.read_text()
        def physical():
            exec(compile(physical_source,str(worker.ENTRY),'exec'),
                 {'__name__':'__main__','__file__':str(worker.ENTRY)})
        physical()
        sys.argv=[str(worker.ENTRY),'--run','--plan','/wrong/absent.json','--mode','candidate','--output','/wrong/absent']
        rejected(physical)
    finally:sys.argv=saved_argv
    old_rank=os.environ.get('LOCAL_RANK');os.environ['LOCAL_RANK']='0'
    try:tensors=factory_controls(worker,prep)
    finally:
        if old_rank is None:os.environ.pop('LOCAL_RANK',None)
        else:os.environ['LOCAL_RANK']=old_rank
    source_path=HERE.parents[1]/'.venv/lib/python3.12/site-packages/torch/distributed/fsdp/_fully_shard/_fsdp_collectives.py'
    raw=source_path.read_text()
    assert hashlib.sha256(raw.encode()).hexdigest()==component.COLLECTIVES_SHA
    tree=ast.parse(raw)
    node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='foreach_reduce')
    original=ast.get_source_segment(raw,node)
    changed=component.reduction_source(original)
    assert changed.replace(component.CALL,'',1)==original
    assert changed.index('_capture_incoming')<changed.index('foreach_reduce_scatter_copy_in')<changed.index('unsharded_grads.clear')
    capture_negatives=capture_controls(component)
    assert not any(name in sys.modules for name in ('torch','numpy','triton','safetensors'))
    record=dict(schema='sft31_numerical_capture_source_proof_v1',passed=True,
        CPU=44,CUDA_VISIBLE_DEVICES='',math_threads=1,seconds=time.monotonic()-began,
        peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,source_metadata_read=reads,
        capture_tensor_sha256=tensors,negative_controls=3+capture_negatives,
        gates=dict(physical_default_off=True,physical_wrong_AP_before_provider=True,
            both_actual_factories_and_compiler_callbacks=True,whole_terminal_export_inverse=True,
            exact_Adam1_stop_and_account=True,selected_warm_Adam1_policy_guard=True,
            native_pre_copy_cast_clear_source_inverse=True,
            represented_GPU_clone_lifetime_RAM_only=True,late_export_failure_retains_clones_and_partial=True,
            native_caller_restored=True,no_real_framework_GPU_payload_reads=True),
        reused_scope='Unchanged MC and combined native operation/cache/placement proofs; no repeated numerical fixtures',
        qualification=worker.QUALIFICATION,actual_root_admission=False,actual_capture=False,
        holds=['Independent source review','Fresh numerical AP/cost/authority and pinned one-update controller',
               'Actual six-GPU paired capture','Predeclared reduction error envelope before array inspection'])
    out=HERE/(PREFIX+'source-proof-v1.json')
    assert not out.exists()
    out.write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'passed':True,'gates':len(record['gates']),'read_bytes':reads['bytes'],'seconds':record['seconds']}))

if __name__=='__main__':main()
