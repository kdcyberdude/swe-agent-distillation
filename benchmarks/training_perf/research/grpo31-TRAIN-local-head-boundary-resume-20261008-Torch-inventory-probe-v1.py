"""Bounded actual Torch import-namespace witness, no head arithmetic."""
import hashlib,json,os
from pathlib import Path
import resource,signal,sys,time
started=time.monotonic()
if os.environ.get('CUDA_VISIBLE_DEVICES')!='' or sorted(os.sched_getaffinity(0))!=[45]:raise ValueError('Exact emptyCUDA/CPU45 allocation')
signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Torch namespace30s')));signal.alarm(30)
import torch
sys.path.insert(0,'/home/kd/Desktop/proj/gemma_swe/benchmarks')
import resum_training
rows=[]
for name,module in sorted(sys.modules.copy().items()):
    namespace=vars(module) if module is not None else {}
    value=namespace.get('__file__')
    if name in ('torch.classes','torch.ops') or (value and not Path(value).is_absolute()):
        dynamic=getattr(module,'__file__',None)
        rows.append({'module':name,'class_module':type(module).__module__,'class_name':type(module).__name__,
            'namespace_name':namespace.get('__name__'),'namespace_file':value,'dynamic_file_type':type(dynamic).__name__,
            'dynamic_file_repr':repr(dynamic),'spec_repr':repr(namespace.get('__spec__')),
            'declared_real_file':bool(value and Path(value).is_absolute() and Path(value).is_file())})
report={'schema':'actual_Torch_pseudo_module_inventory_probe_v1','status':'PASS','Torch_version':torch.__version__,
    'rows':rows,'CPU_affinity':sorted(os.sched_getaffinity(0)),'AS_limit_bytes':resource.getrlimit(resource.RLIMIT_AS)[0],
    'peak_RSS_bytes':int(next(line.split()[1] for line in Path('/proc/self/status').read_text().splitlines() if line.startswith('VmHWM:')))*1024,
    'wall_seconds':time.monotonic()-started,'GPU_kernel_calls':0,'new_model_operand_reads':0,'head_math_calls':0}
if report['peak_RSS_bytes']>2**30:raise ValueError('RSS1GiB ceiling')
p=Path('/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/grpo31-TRAIN-local-head-boundary-resume-20261008-Torch-inventory-probe-result-v1.json')
with p.open('x') as f:json.dump(report,f,sort_keys=True);f.write('\n')
print(json.dumps(report,sort_keys=True));signal.alarm(0)
