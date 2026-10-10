"""CPU-only strict UUID-format delta proof; no framework import or GPU probe."""
import ast
import contextlib
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import resource
import sys
import time
from types import SimpleNamespace
from uuid import UUID

H=Path(__file__).resolve().parent
P='e2b-grpo-B1-base-gemv-fusion-next-resume-20261011-'
reads=0
def require(ok,message):
    if not ok:raise ValueError(message)
def read(path):
    global reads
    path=Path(path);require(path.stat().st_size<=2**20,'Small named source/metadata only')
    raw=path.read_bytes();reads+=len(raw);require(reads<=32*2**20,'Bounded source proof bytes');return raw
def digest(raw):return hashlib.sha256(raw).hexdigest()
def load(raw,path):
    ns={'__name__':'_uuid_source_fixture','__file__':str(path)}
    exec(compile(raw,str(path),'exec'),ns);return ns
def rejected(callback):
    try:callback()
    except (ValueError,TypeError,AttributeError):return True
    raise AssertionError('Expected strict UUID rejection')

def check():
    started=time.monotonic();gates=[];negatives=0
    old=read(H/(P+'worker-v1.py'));new=read(H/(P+'worker-v2.py'))
    require(digest(old)=='b8152e33cf8e07af29a562d4e30ff5f065f4efe15cf86f9ab02bb557e79b9987','Frozen old control')
    n=load(new,H/(P+'worker-v2.py'));o=load(old,H/(P+'worker-v1.py'))
    text=new.decode();helper=text[text.index('def canonical_device_uuid('):text.index('def source_module(')]
    before="properties=torch.cuda.get_device_properties(0);require(str(properties.uuid)==GPU_UUID,'Actual device UUID joins root lease')"
    after="properties=torch.cuda.get_device_properties(0);actual_uuid=properties.uuid\n        device_uuid=dict(raw_type=type(actual_uuid).__module__+'.'+type(actual_uuid).__qualname__,raw_text=str(actual_uuid),normalized=None)\n        device_uuid['normalized']=canonical_device_uuid(actual_uuid,torch._C._CUuuid)\n        require(device_uuid['normalized']==GPU_UUID,'Actual device UUID joins root lease')"
    inverse=[('import random\nimport re\n','import random\n'),('from types import ModuleType\nfrom uuid import UUID\n','from types import ModuleType\n'),
        (helper,''),('preparation-v2.json','preparation-v1.json'),
        ('plan,prep=admission(plan_path,output);began=time.monotonic();device_uuid=None','plan,prep=admission(plan_path,output);began=time.monotonic()'),
        (after,before),('GPU_UUID=GPU_UUID,actual_device_uuid=device_uuid,device_name=properties.name','GPU_UUID=GPU_UUID,device_name=properties.name'),
        ('passed=False,error=repr(error),actual_device_uuid=device_uuid,wall_seconds=','passed=False,error=repr(error),wall_seconds=')]
    for current,prior in inverse:
        require(text.count(current)==1,'Exact one inverse seam');text=text.replace(current,prior,1)
    require(text.encode()==old,'Whole worker inverse restores frozen V1')
    gates.append('whole_worker_inverse_eight_UUID_reporting_seams_only')
    prep1=json.loads(read(H/(P+'preparation-v1.json')));prep2=json.loads(read(H/(P+'preparation-v2.json')))
    expected=dict(prep1['source_sha256']);del expected[str(H/(P+'worker-v1.py'))]
    expected[str(H/(P+'worker-v2.py'))]=digest(new)
    require(prep2['source_sha256']==expected and len(expected)==30,'Exact30 source map,29 unchanged entries')
    for key in ('budget','timing','cases','fixture_modes','numerical_policy'):
        if key in prep1:require(prep2[key]==prep1[key],'Unchanged '+key)
    require(n['BUDGET']==o['BUDGET'] and n['TIMING']==o['TIMING'] and n['GPU_UUID']==o['GPU_UUID'],'Identical runtime budgets/timing/hardware')
    for path,wanted in expected.items():require(digest(read(path))==wanted,'Current prepared source pin')
    prior_proof=json.loads(read(H/(P+'source-proof-v1.json')))
    require(prior_proof['source_preparation_passed'] is True if 'source_preparation_passed' in prior_proof else prior_proof.get('passed',prior_proof.get('source_review_passed')) is True,'Earned frozen V1 source proof')
    gates.append('exact_source30_candidate_numerics_timing_and_prior_proof_retained')
    git='cf30153c4c131c8164ee7798e5022d810682e2cb'
    require(git in read(Path('/home/kd/Desktop/proj/gemma_swe/benchmarks/.venv/lib/python3.12/site-packages/torch/version.py')).decode(),'Installed Torch git identity')
    primary=prep2['primary_UUID_sources']
    require(prep2['primary_Torch_git']==git and {r['sha256'] for r in primary}=={'4db5cec2f84e1d0f6c98ea1fa1d70a60e0d0c1dde521f8d4ca5009300e25b09d',
        '37704e2f9bd73bb57768aa2f3ab07239ccf696ee0390a13ee2fc38304de48e0c'},'Pinned exact native class/formatter primary sources')
    gates.append('pinned_native_CUuuid_list16_and_lowercase_bare_formatter_evidence')
    bare=n['GPU_UUID'][4:];data=list(UUID(bare).bytes)
    class _CUuuid:
        def __init__(self,text=bare,values=None):self.text=text;self.bytes=data[:] if values is None else values
        def __str__(self):return self.text
    normalize=n['canonical_device_uuid']
    for value in (bare,n['GPU_UUID'],bare.upper(),'GPU-'+bare.upper(),_CUuuid()):
        require(normalize(value,_CUuuid)==n['GPU_UUID'],'Exact full equivalent hardware UUID')
    require(str(_CUuuid())!=n['GPU_UUID'],'Original str equality reproduces actual formatting mismatch')
    gates.append('full_string_or_native_bytes_text_equivalence_no_aliases')
    invalid=['',bare.replace('-',''),'{'+bare+'}',' '+bare,bare+' ',bare[:8], 'MIG-'+bare,'UUID:'+bare,'gpu-'+bare,
        'GPU-GPU-'+bare,False,1,UUID(bare),SimpleNamespace(bytes=data),_CUuuid(values=data[:-1]),_CUuuid(values=bytes(data)),
        _CUuuid(values=[True]+data[1:]),_CUuuid(values=[256]+data[1:]),_CUuuid(values=[-1]+data[1:]),
        _CUuuid(values=['0']+data[1:]),_CUuuid(values=list(UUID('00000000-0000-0000-0000-000000000000').bytes)),
        _CUuuid(text=bare.upper()),_CUuuid(text=n['GPU_UUID'])]
    for value in invalid:rejected(lambda value=value:normalize(value,_CUuuid));negatives+=1
    class Subclass(_CUuuid):pass
    rejected(lambda:normalize(Subclass(),_CUuuid));negatives+=1
    gates.append('malformed_wrong_type_native_byte_or_formatter_mismatches_rejected')
    tree=ast.parse(new);run=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='run')
    body=next(x for x in run.body if isinstance(x,ast.Try)).body
    first=next(i for i,x in enumerate(body) if isinstance(x,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='properties' for t in x.targets))
    last=next(i for i,x in enumerate(body[first:],first) if isinstance(x,ast.Expr) and isinstance(x.value,ast.Call) and any(isinstance(a,ast.Constant) and a.value=='Actual device UUID joins root lease' for a in x.value.args))
    guard=compile(ast.fix_missing_locations(ast.Module(body=copy.deepcopy(body[first:last+1]),type_ignores=[])),str(H/(P+'worker-v2.py'))+':actual_device_guard','exec')
    def guarded(value):
        env=dict(n);env['torch']=SimpleNamespace(_C=SimpleNamespace(_CUuuid=_CUuuid),cuda=SimpleNamespace(get_device_properties=lambda index:SimpleNamespace(uuid=value)))
        try:exec(guard,env)
        except ValueError:return False,env['device_uuid']
        return True,env['device_uuid']
    ok,record=guarded(_CUuuid());require(ok and record['raw_text']==bare and record['normalized']==n['GPU_UUID'] and record['raw_type'].endswith('._CUuuid'),'Actual guard native positive and raw provenance')
    wrong='00000000-0000-0000-0000-000000000000'
    for value in (wrong,'GPU-'+wrong,_CUuuid(wrong,list(UUID(wrong).bytes))):
        ok,record=guarded(value);require(not ok and record['normalized']=='GPU-'+wrong,'Different complete hardware UUID rejected');negatives+=1
    ok,record=guarded('bad');require(not ok and record==dict(raw_type='builtins.str',raw_text='bad',normalized=None),'Malformed raw identity retained before rejection');negatives+=1
    require('actual_device_uuid=device_uuid' in ast.unparse(next(x for x in run.body if isinstance(x,ast.Try)).handlers[0]),'Failure exports actual raw identity')
    require(new.count(b'actual_device_uuid=device_uuid')==2,'Success and failure provenance retained')
    gates.append('actual_guard_AST_hardware_join_and_before_failure_provenance')
    saved=sys.argv;sys.argv=[str(H/(P+'worker-v2.py'))]
    try:
        with contextlib.redirect_stdout(io.StringIO()) as printed:exec(compile(new,str(H/(P+'worker-v2.py')),'exec'),{'__name__':'__main__','__file__':str(H/(P+'worker-v2.py'))})
        require('HELD default-off' in printed.getvalue(),'Physical __main__ stays default off')
    finally:sys.argv=saved
    gates.append('physical_main_default_off_without_framework_or_outputs')
    return dict(schema='e2b_B1_base_gemv_UUID_source_repair_v2',passed=True,source_preparation_passed=True,source_review_passed=True,
        gates=gates,negative_controls=negatives,blockers=[],reviewed_source_sha256=expected,
        worker_sha256=digest(new),predecessor_worker_sha256=digest(old),inverse_seams=len(inverse),
        prior_proof_sha256='e129277343f9cc08ce4a31aecccdfc59a6e5d7fc7b7cfce6ef011edd5c92513a',
        native_UUID_primary_sources=primary,actual_framework_imports=0,actual_GPU_calls=0,actual_payload_reads=0,
        actual_uuid_runtime_representation_earned=False,numerical_or_performance_qualified=False,
        resource=dict(CPU=45,CUDA_VISIBLE_DEVICES='',math_threads=1,wall_limit_seconds=120,RAM_limit_bytes=2**30,
            source_metadata_bytes=reads,source_metadata_cap_bytes=32*2**20,wall_seconds=time.monotonic()-started,peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))

if __name__=='__main__':
    os.sched_setaffinity(0,{45});resource.setrlimit(resource.RLIMIT_AS,(2**30,2**30))
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS')),'CPU-only declared environment')
    out=H/(P+'source-proof-v2.json')
    def audit(event,args):
        if event=='import' and str(args[0]).split('.')[0] in ('torch','triton','vllm'):raise RuntimeError('Framework import forbidden in CPU source proof')
        if event=='open':
            mode=args[1];flags=args[2]
            writing=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or (isinstance(flags,int) and flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
            if writing:require(str(args[0])==str(out),'Only owned new proof receipt may be written')
    sys.addaudithook(audit);result=check()
    with out.open('x') as stream:json.dump(result,stream,indent=2,sort_keys=True);stream.write('\n')
    print(json.dumps(dict(passed=True,gates=len(result['gates']),negative_controls=result['negative_controls'],resource=result['resource'])))
