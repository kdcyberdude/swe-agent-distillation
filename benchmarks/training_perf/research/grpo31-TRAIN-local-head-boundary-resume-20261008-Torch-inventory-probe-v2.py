"""Actual Torch namespace and repaired strict inventory; no head arithmetic."""
import hashlib,importlib.util,json,os
from pathlib import Path
import resource,signal,sys,time,types
H=Path(__file__).resolve().parent
PREFIX='grpo31-TRAIN-local-head-boundary-resume-20261008'
ROOT=H.parents[2]
def pin(path):
    with Path(path).open('rb') as f:return {'path':str(path),'sha256':hashlib.file_digest(f,'sha256').hexdigest()}
started=time.monotonic()
if os.environ.get('CUDA_VISIBLE_DEVICES')!='' or sorted(os.sched_getaffinity(0))!=[45]:raise ValueError('Exact emptyCUDA/CPU45 allocation')
signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Torch namespace30s')));signal.alarm(30)
old=H/(PREFIX+'-worker-v1.py');new=H/(PREFIX+'-worker-v2.py')
a=old.read_text();b=new.read_text();lo=a.index('def inventory(sources):');hi=a.index('\n\ndef admission(',lo)
start=b.index('def inventory(sources):');end=b.index('\n\ndef admission(',start)
if b.replace(b[start:end],a[lo:hi]).replace("'-preparation-v2.json'","'-preparation-v1.json'").replace("'-admitted-plan-v2.json'","'-admitted-plan-v1.json'")!=a:raise ValueError('Every original worker byte outside inventory/routes unchanged')
import torch
sys.path.insert(0,str(ROOT/'benchmarks'))
import resum_training
spec=importlib.util.spec_from_file_location('_grpo31_actual_strict_inventory_worker2',new)
module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
rows=[]
for name,m in sorted(sys.modules.copy().items()):
    v=vars(m) if m is not None else {};value=v.get('__file__')
    if name in ('torch.classes','torch.ops') or (value and not Path(value).is_absolute()):
        dynamic=getattr(m,'__file__',None)
        rows.append({'module':name,'class_module':type(m).__module__,'class_name':type(m).__name__,
            'namespace_name':v.get('__name__'),'namespace_file':value,'dynamic_file_type':type(dynamic).__name__,
            'dynamic_file_repr':repr(dynamic),'spec_repr':repr(v.get('__spec__')),
            'declared_real_file':bool(value and Path(value).is_absolute() and Path(value).is_file())})
sources={str(Path(path).resolve()):pin(Path(path).resolve())['sha256'] for m in sys.modules.copy().values()
    if m is not None and (path:=vars(m).get('__file__')) and Path(path).is_absolute()
    and Path(path).resolve().is_relative_to(ROOT) and not Path(path).resolve().is_relative_to(ROOT/'benchmarks/.venv')}
positive=module.inventory(sources)
negative=types.ModuleType('_grpo31_source_fixture_missing_owned');negative.__file__=str(ROOT/'_grpo31_missing_owned_inventory_fixture.py')
sys.modules[negative.__name__]=negative
try:
    module.inventory(sources)
except ValueError as error:
    missing=str(error)
    if not missing.startswith('Owned repository import file missing: '):raise
else:raise ValueError('Missing real owned source must fail')
finally:sys.modules.pop(negative.__name__,None)
try:
    module.inventory({key:value for key,value in sources.items() if key!=str(new)})
except ValueError as error:
    unpinned=str(error)
    if not unpinned.startswith('Unpinned repository import: '):raise
else:raise ValueError('Unpinned existing repository source must fail')
report={'schema':'actual_Torch_strict_inventory_repair_proof_v1','status':'PASS','Torch_version':torch.__version__,
    'worker1':pin(old),'worker2':pin(new),'proof_source':pin(Path(__file__).resolve()),
    'exact_byte_inverse_outside_inventory_and_two_metadata_routes':True,
    'actual_worker_inventory_positive':positive,'missing_owned_file_negative':missing,'unpinned_existing_owned_file_negative':unpinned,
    'actual_pseudo_modules':rows,'original_positive_checkpoint_hooks_reused':pin(H/(PREFIX+'-Torch-CPU-probe-result-v3.json')),
    'CPU_affinity':sorted(os.sched_getaffinity(0)),'AS_limit_bytes':resource.getrlimit(resource.RLIMIT_AS)[0],
    'peak_RSS_bytes':int(next(line.split()[1] for line in Path('/proc/self/status').read_text().splitlines() if line.startswith('VmHWM:')))*1024,
    'wall_seconds':time.monotonic()-started,'GPU_kernel_calls':0,'new_model_operand_reads':0,'head_math_calls':0,
    'whole_policy_or_gradient_numerical_qualification':False}
if report['peak_RSS_bytes']>2**30:raise ValueError('RSS1GiB ceiling')
p=H/(PREFIX+'-Torch-inventory-probe-result-v2.json')
with p.open('x') as f:json.dump(report,f,sort_keys=True);f.write('\n')
print(json.dumps({'status':'PASS','result':pin(p),'wall_seconds':report['wall_seconds'],'pseudo':rows}));signal.alarm(0)
