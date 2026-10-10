"""Bounded stdlib proof only; no framework, retained tensor payload, AP or GPU."""
import ast
import contextlib
import copy
from decimal import Decimal
from fractions import Fraction
import hashlib
import io
import json
from pathlib import Path
import runpy
import struct
import sys
import tempfile
import time
import types

HERE=Path(__file__).resolve().parent
PREFIX='sft31-current-attention-reference-accuracy-resume-20261010-'
WORKER=HERE/(PREFIX+'centered-row-worker-v1.py')
PREP=HERE/(PREFIX+'centered-row-preparation-v1.json')
OUTPUT=HERE/(PREFIX+'centered-row-proof-v1.json')
began=time.monotonic();logical=0;checks=[]


def read(path):
    global logical
    data=path.read_bytes();logical+=len(data)
    assert len(data)<=4*2**20 and logical<=32*2**20
    return data


def module(path,data):
    m=types.ModuleType('frozen_source_proof');m.__file__=str(path)
    exec(compile(data,str(path),'exec'),m.__dict__)
    return m


def ok(name,value):
    assert value,name
    checks.append(name)


def reject(name,call):
    try:call()
    except ValueError:checks.append(name);return
    raise AssertionError(name)


class NoFramework:
    def find_spec(self,fullname,*_):
        if fullname.split('.')[0] in ('torch','numpy','pynvml','transformers'):
            raise AssertionError('Framework import in stdlib proof: '+fullname)


blocker=NoFramework();sys.meta_path.insert(0,blocker)
source=read(WORKER);plan=json.loads(read(PREP));W=module(WORKER,source)
for ref in plan['sources']:
    data=read(Path(ref['path']))
    ok('pin:'+Path(ref['path']).name,len(data)==ref['bytes'] and hashlib.sha256(data).hexdigest()==ref['sha256'])
ok('prep_registry_exact',{r['path']:r['sha256'] for r in plan['sources']}==plan['source_sha256'])
ok('held_default_off',plan['default_off'] is True and plan['dispatch_allowed'] is False and not plan['dispatch_eligible'])
ok('qualification_all_held',not any(plan['qualification'].values()))
old_argv=sys.argv;sys.argv=[str(WORKER)];capture=io.StringIO()
try:
    with contextlib.redirect_stdout(capture):runpy.run_path(str(WORKER),run_name='__main__')
finally:sys.argv=old_argv
ok('actual_default_off_no_framework_or_payload',json.loads(capture.getvalue())=={'default_off':True,'framework_GPU_calls':0,'payload_bytes_read':0})

D_source=read(Path(plan['D_worker']['path']));D=module(Path(plan['D_worker']['path']),D_source)
private=W.inherited_admission(D,D_source.decode());nodes={n.name:ast.get_source_segment(D_source.decode(),n) for n in ast.parse(D_source).body if isinstance(n,ast.FunctionDef)}
old="'sft31_current_attention_internal_FP32_delta_resume_20261010_v2'"
changed=nodes['admission'].replace(old,repr(W.JOB))
ok('whole_inherited_admission_inverse_one_job_literal',nodes['admission'].count(old)==1 and changed.replace(repr(W.JOB),old)==nodes['admission'])
ok('private_bindings_no_D_mutation',private.__globals__ is not D.__dict__ and private.__globals__['ENTRY']==W.ENTRY and D.ENTRY!=W.ENTRY)
queue=private.__globals__['queue_contract'];private.__globals__['sha']=lambda p:'pinned:'+p.name
output=W.ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/W.JOB/'worker'
job=dict(label=plan['job_label'],source_sha256={**plan['source_sha256'],str(W.PREP):'pinned:'+W.PREP.name,str(W.AP):'pinned:'+W.AP.name},
 command=plan['held_command'],kind='diagnostic',gpus=[1],cpu_threads=1,worker_threads=1,max_ram_gib=4,timeout_seconds=60,
 max_gpu_memory_mib={'1':5120},environment={})
queue(plan,output,job,actual_runtime=False);ok('actual_private_queue_concrete_output',True)
for key,value in [('label','wrong_job'),('gpus',[0]),('cpu_threads',2),('timeout_seconds',61),('max_ram_gib',5),('environment',{'CUBLAS_WORKSPACE_CONFIG':':4096:8'})]:
    bad=copy.deepcopy(job);bad[key]=value
    reject('queue_reject_'+key,lambda bad=bad:queue(plan,output,bad,actual_runtime=False))
bad=copy.deepcopy(job);bad['source_sha256']['extra']='not_allowed'
reject('queue_reject_extra_source',lambda:queue(plan,output,bad,actual_runtime=False))
bad=copy.deepcopy(job);bad['command'][-1]='{output}/worker'
reject('queue_reject_double_worker_output',lambda:queue(plan,output,bad,actual_runtime=False))

# Execute the actual new guards with small declarations, without making a future AP.
admission=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='admission')
guards=[n for n in admission.body if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call) and isinstance(n.value.func,ast.Name) and n.value.func.id=='require']
def guard(index,scope):exec(compile(ast.fix_missing_locations(ast.Module(body=[guards[index]],type_ignores=[])),'actual_guard','exec'),{'require':W.require,**scope})
sc={'prep':plan,'plan':{**copy.deepcopy(plan),'default_off':False,'dispatch_allowed':True,'root_source_admission':{}}}
guard(1,sc);ok('actual_protected_AP_guard_positive',True)
bad=copy.deepcopy(sc);bad['plan']['cost']['allocator_bytes']+=1
reject('actual_AP_reject_changed_resource',lambda:guard(1,bad))
reject('actual_AP_reject_unadmitted_future',lambda:guard(1,{'prep':plan,'plan':plan}))
closed=dict(schema='root_native_internal_FP32_delta_runtime_closure_v2',status='CLOSED_INTERNAL_FP32_DELTA4_ACTUAL_NATIVE_REPEATS_CAPTURED_ROWS_EXACT_ACCURACY_HELD',
 closure_passed=True,actual_CUDA_fixture_eligible=True,gates={'source':True,'lease':True,'cleanup':True},qualification=plan['qualification'],result=plan['incoming_result'])
incoming=dict(flags_restored=True,owned_allocator_cleanup_pass=True,secondary_cleanup_errors=[],qualification=plan['qualification'],full_native_calls=4)
sc={'plan':plan,'closed':closed,'incoming':incoming};guard(3,sc);ok('actual_retained_D_closure_guard_positive',True)
for key,value in [('closure_passed',False),('actual_CUDA_fixture_eligible',False),('gates',{'source':True,'lease':False})]:
    bad=copy.deepcopy(sc);bad['closed'][key]=value
    reject('actual_D_reject_'+key,lambda bad=bad:guard(3,bad))
bad=copy.deepcopy(sc);bad['incoming']['owned_allocator_cleanup_pass']=False
reject('actual_D_reject_cleanup',lambda:guard(3,bad))
sc={'plan':plan,'meta':dict(groups=8,window=None,scaling=1.0,dropout=0.0)};guard(4,sc);ok('actual_exact_row_guard_positive',True)
bad=copy.deepcopy(sc);bad['plan']['row_ids'][1][2]-=1
reject('actual_reject_different_selected_row',lambda:guard(4,bad))
bad=copy.deepcopy(sc);bad['meta']['window']=1024
reject('actual_reject_different_mask',lambda:guard(4,bad))

bits=[0,0x80000000,1,0x007fffff,0x00800000,0x3f800000,0xbf000000,0x7f7fffff]*64
packed=b''.join(struct.pack('<I',x) for x in bits)
case={'FP32_incoming_decimal':[str(Decimal.from_float(x[0])) for x in struct.iter_unpack('<f',packed)],'FP32_incoming_sha256':hashlib.sha256(packed).hexdigest()}
ok('actual_incoming_FP32_zero_subnormal_normal_roundtrip',W.incoming_bytes(case)==packed)
bad=copy.deepcopy(case);bad['FP32_incoming_decimal'][5]='2'
reject('incoming_reject_changed_operand_digest',lambda:W.incoming_bytes(bad))
bad=copy.deepcopy(case);bad['FP32_incoming_decimal'][0]='NaN'
reject('incoming_reject_nonfinite',lambda:W.incoming_bytes(bad))

meta={'tensors':{name:{'shape':shape} for name,shape in [('Q',[1,32,1924,512]),('gQ',[1,32,1924,512]),('K',[1,4,1924,512]),('V',[1,4,1924,512]),('gO',[1,1924,32,512])]}}
ranges=W.selections(meta,plan['row_ids'])
ok('exact_ten_selected_ranges4694016B',len(ranges)==10 and sum(x[2] for x in ranges.values())==4694016)
ok('head21_maps_realKV2_causal1299',ranges['1.K']==('K',2*1924*1024,1299*1024))
ok('incoming_row_token_major',ranges['1.gO']==('gO',(1298*32+21)*1024,1024))

# Run the real row_math source with exact rational symbolic operands. This checks
# composition, shifts, first-pivot ties and the singleton path, not GPU FP32 rounding.
class Scalar(Fraction):
    def item(self):return float(self)


class Array:
    dtype='FP32'
    def __init__(self,data):self.data=data;self.shape=(len(data),len(data[0])) if data and isinstance(data[0],list) else (len(data),)
    def __len__(self):return len(self.data)
    def __getitem__(self,key):
        value=self.data[key]
        return Array(value) if isinstance(key,slice) or isinstance(value,list) else Scalar(value)
    def clone(self):return Array(copy.deepcopy(self.data))
    def op(self,other,fn):
        if len(self.shape)==2:
            return Array([[fn(Fraction(x),Fraction(other.data[j] if isinstance(other,Array) else other)) for j,x in enumerate(row)] for row in self.data])
        return Array([fn(Fraction(x),Fraction(other.data[i] if isinstance(other,Array) else other)) for i,x in enumerate(self.data)])
    def __mul__(self,other):return self.op(other,lambda a,b:a*b)
    def __rmul__(self,other):return self.__mul__(other)
    def __sub__(self,other):return self.op(other,lambda a,b:a-b)
    def __eq__(self,other):return Array([x==other for x in self.data])
    def max(self):return Scalar(max(self.data))
    def sum(self,dtype=None):return Scalar(sum(self.data))
    def all(self):return all(self.data)
    def matmul(self,other):
        if len(self.shape)==2:return Array([sum(Fraction(x)*Fraction(y) for x,y in zip(row,other.data)) for row in self.data])
        return Array([sum(Fraction(x)*Fraction(row[j]) for x,row in zip(self.data,other.data)) for j in range(other.shape[1])])


class Indices:
    def __init__(self,array):self.values=[i for i,v in enumerate(array.data) if v]
    def __getitem__(self,key):return Scalar(self.values[key[0]])


class SymbolicTorch:
    float32='FP32'
    def __init__(self,p):self.p=Array(p)
    def softmax(self,logits,dim):return self.p.clone()
    def nonzero(self,value,as_tuple=False):return Indices(value)
    def isfinite(self,value):return Array([True]*len(value))
    def zeros_like(self,value):return Array([Fraction(0)]*len(value))


def padded(values):return list(map(Fraction,values))+[Fraction(0)]*(512-len(values))
q=Array(padded([1,2]));k=Array([padded([3,4]),padded([-1,7]),padded([9,-2])]);v=Array([padded([2,8]),padded([4,-3]),padded([-6,1])]);dO=Array(padded([2,-1]))
ordinary,centered,diagnostics=W.row_math(SymbolicTorch([Fraction(2,5),Fraction(2,5),Fraction(1,5)]),q,k,v,dO,Fraction(1))
ok('actual_row_math_exact_normalized_shift_identity',ordinary.data==centered.data and any(ordinary.data))
ok('actual_first_maximum_tie_pivot',diagnostics['pivot']==0)
single=W.row_math(SymbolicTorch([Fraction(1)]),q,k[:1],v[:1],dO,Fraction(1))
ok('actual_singleton_exact_zero_branch',single[2]['singleton_exact_zero'] and not any(single[0].data) and not any(single[1].data))
ordinary,centered,_=W.row_math(SymbolicTorch([Fraction(1,2),Fraction(1,2),Fraction(1,10)]),q,k,v,dO,Fraction(1))
ok('nonunit_probability_sum_identity_limitation_retained',ordinary.data!=centered.data)

selected=module(Path(plan['selected_worker']['path']),read(Path(plan['selected_worker']['path'])))
ok('original_0_01_equal_boundary_pass',selected.compare([Decimal('1.01')],[Decimal(1)],120)['unchanged_0_01_row_failure_diagnostic'] is False)
ok('original_0_01_above_boundary_fail',selected.compare([Decimal('1.010001')],[Decimal(1)],120)['unchanged_0_01_row_failure_diagnostic'] is True)
ok('original_zero_reference_unknown_row_limit',selected.compare([Decimal(0)],[Decimal(0)],120)['unchanged_0_01_row_failure_diagnostic'] is None)

# Execute the real finally/exit statements with scalar-only fake cleanup APIs.
run_node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='run')
run_try=next(n for n in run_node.body if isinstance(n,ast.Try))
exit_code=compile(ast.fix_missing_locations(ast.Module(body=run_try.finalbody+run_node.body[-2:],type_ignores=[])),'actual_finally_and_exit','exec')
def fail_restore(*_):raise OSError('restore_secondary')
cuda=types.SimpleNamespace(is_initialized=lambda:True,synchronize=lambda:None,empty_cache=lambda:None,memory_allocated=lambda:0)
fake_torch=types.SimpleNamespace(cuda=cuda,_C=types.SimpleNamespace(_cuda_clearCublasWorkspaces=lambda:None))
with tempfile.TemporaryDirectory(prefix='centered-row-source-proof-') as temporary:
    def cleanup_scope(name,primary,restore):
        return dict(torch=fake_torch,D=types.SimpleNamespace(restore_flags=restore),flags=(False,)*5,initial=0,
            primary=primary,report={'primary_error':str(primary) if primary else None,'secondary_cleanup_errors':[]},
            output=Path(temporary)/name,began=began,done=types.SimpleNamespace(set=lambda:None),
            gc=types.SimpleNamespace(collect=lambda:0),time=time,json=json,signal=types.SimpleNamespace(alarm=lambda _:None),
            require=W.require,sys=sys)
    primary=RuntimeError('original_primary');scope=cleanup_scope('primary',primary,fail_restore)
    try:exec(exit_code,scope)
    except RuntimeError as error:ok('actual_finally_preserves_primary_with_restore_failure',error is primary and scope['report']['flags_restored'] is False and len(scope['report']['secondary_cleanup_errors'])==1)
    else:raise AssertionError('Primary incorrectly accepted')
    scope=cleanup_scope('cleanup_only',None,fail_restore)
    reject('actual_cleanup_only_failure_rejects',lambda:exec(exit_code,scope))
    scope=cleanup_scope('clean',None,lambda *_:None);exec(exit_code,scope)
    ok('actual_clean_flags_and_zero_allocator_exit',scope['report']['flags_restored'] is True and scope['report']['owned_allocator_cleanup_pass'] is True)

sys.meta_path.remove(blocker)
result={'status':'CENTERED_ROW_STDLIB_SOURCE_PROOF_PASS_RUNTIME_AND_NUMERICS_HELD',
 'source':{'path':str(WORKER),'bytes':len(source),'sha256':hashlib.sha256(source).hexdigest()},
 'preparation':{'path':str(PREP),'bytes':PREP.stat().st_size,'sha256':hashlib.sha256(PREP.read_bytes()).hexdigest()},
 'checks':checks,'check_count':len(checks),'logical_small_source_bytes':logical,'whole_seconds':time.monotonic()-began,
 'framework_GPU_calls':0,'retained_tensor_payload_bytes_read':0,'AP_MF_dispatches':0,
 'proof_scope':'Actual inherited private queue/guard code and row_math composition with exact rational symbolic operands. No actual Torch/CUDA constructor, FP32 roundoff, retained row evaluation or runtime eligibility proof.',
 'qualification':plan['qualification']}
body=json.dumps(result,indent=2,allow_nan=False)+'\n';assert len(body.encode())<=2**20
OUTPUT.write_text(body)
print(json.dumps({'status':result['status'],'checks':len(checks),'source_bytes':logical,'seconds':result['whole_seconds'],'proof_sha256':hashlib.sha256(body.encode()).hexdigest()}))
