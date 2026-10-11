"""Source/metadata-only proof; tiny scalar FP32 fixtures, no NumPy or actual arrays."""
import ast, hashlib, io, json, math, os, resource, struct, sys, time
from pathlib import Path
from types import ModuleType
from contextlib import redirect_stdout
ROOT=Path('/home/kd/Desktop/proj/gemma_swe');H=ROOT/'benchmarks/training_perf/research'
P='sft31-first-local-Z-reference-prep-resume-20261011-'
READOUT=H/'sft31-first-local-array-root-resume-20261011-array-readout-v1.json'
READOUT_SHA='dc13fdeb06272328b8939b640f2f110b9693e37e02150d5904d4afe511a5a47e'

def f32(value):return struct.unpack('<f',struct.pack('<f',value))[0]

class Vector:
    def __init__(self,values):self.values=tuple(values);self.shape=(len(values),)
    def __getitem__(self,key):
        if isinstance(key,tuple):key=key[-1]
        return Vector(self.values[key]) if isinstance(key,slice) else self.values[key]
class NP:
    float32='FP32'
    @staticmethod
    def add(a,b,dtype):
        assert dtype==NP.float32 and len(a.values)==len(b.values)
        return Vector([f32(x+y) for x,y in zip(a.values,b.values)])
    @staticmethod
    def concatenate(rows,axis):
        assert axis==-1;return Vector([x for row in rows for x in row.values])

def main():
    start=time.monotonic();resource.setrlimit(resource.RLIMIT_AS,(2**30,2**30))
    assert os.sched_getaffinity(0)=={44} and os.environ['CUDA_VISIBLE_DEVICES']==''
    path=H/(P+'reference-v1.py');raw=path.read_bytes();module=ModuleType('source_reference');module.__file__=str(path)
    before=set(sys.modules);exec(compile(raw,str(path),'exec'),vars(module));assert not any(n in sys.modules for n in ('numpy','torch','triton','vllm'))
    negatives=0
    for n in (-1,2**24,True):
        try:module.gamma(n)
        except ValueError:negatives+=1
        else:raise AssertionError('Gamma accepted invalid dimension')
    assert module.gamma(0)==0 and module.gamma(13)==13*2**-24/(1-13*2**-24)
    assert module.pairwise(NP,Vector([1.,2.,3.]))==6.
    assert module.pairwise(NP,Vector([1.,2.,3.,4.,5.]))==15.
    assert module.pairwise(NP,Vector([2**25,1.,-2**25,1.]))==0.
    policy=module.reference_policy();assert policy['tree_height']==13 and policy['native_bound_applicable'] is False
    assert policy['approved_operation_acceptance_threshold'] is None and policy['whole_gradient_acceptance_threshold'] is None
    tree=ast.parse(raw);compute=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='_compute')
    calls=[n for n in ast.walk(compute) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)]
    assert not any(n.func.attr in ('matmul','dot','einsum') for n in calls)
    for n in calls:
        if n.func.attr=='multiply':assert any(k.arg=='dtype' and ast.unparse(k.value)=='np.float32' for k in n.keywords)
    compare=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='compare_chunk')
    assert ast.unparse(compare).count('np.array_equal')==2
    assert 'outside_interval_is_native_error_verdict=False' in raw.decode()
    prior=list(sys.argv);stdout=io.StringIO()
    try:
        sys.argv=[str(path)]
        with redirect_stdout(stdout):exec(compile(raw,str(path),'exec'),dict(__name__='__main__',__file__=str(path)))
    finally:sys.argv=prior
    assert 'DEFAULT_OFF' in stdout.getvalue() and not any(n in sys.modules for n in ('numpy','torch','triton','vllm'))
    report_raw=READOUT.read_bytes();assert len(report_raw)==104425 and hashlib.sha256(report_raw).hexdigest()==READOUT_SHA
    d=json.loads(report_raw);assert d['passed'] and d['independent_payload_SHA'] and d['physical_headers_verified'] and d['finite_captured_components']
    assert d['paired_component_count']==40 and d['thresholds']==dict(operation_acceptance=None,whole_gradient=None,significant_outlier=None)
    rows={x['name']:x for x in d['rows']};stem='text_model.layers.0.self_attn.q_proj'
    for suffix in ('chunk0.X','chunk1.X','weight.A','weight.B'):
        row=rows[stem+'.'+suffix];assert row['exact_equal_coordinates']==math.prod(row['shape'])
    b=rows[stem+'.weight.B'];assert b['control']['finite_abs_p50_p95_p99_max'][-1]==b['candidate']['finite_abs_p50_p95_p99_max'][-1]==0
    assert rows[stem+'.chunk0.Z']['control_capture_ordinal']==3
    out=dict(schema='sft31_same_input_Z_reference_source_proof_v1',passed=True,source_only=True,reference_sha256=hashlib.sha256(raw).hexdigest(),
        gates=['Finite source-derived gamma/conditioning policy with no active native threshold','Actual shared pairwise FP32 addition helper with odd/cancellation tiny scalar fixtures','FP32 explicit products/no BLAS or TF32 and exact common-input gate','Physical default-off imports no NumPy/framework','Pinned compact actual diagnostic joins first local layer0q X/A/B and zero-B forward-causality scope'],
        negatives=negatives,actual_arrays_read=0,actual_reference_evaluated=False,actual_GPU_framework_calls=0,
        NumPy_matrix_smoke_runtime_held=True,native_accumulation_precision_contract_held=True,qualification_held=True,
        resource=dict(CPU=44,math_threads=1,CUDA_VISIBLE_DEVICES='',elapsed_seconds=time.monotonic()-start,source_metadata_bytes_read=len(raw)+len(report_raw),peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    f=H/(P+'proof-v1.json');assert not f.exists();f.write_text(json.dumps(out,indent=2,sort_keys=True)+'\n');print(json.dumps(out))

if __name__=='__main__':main()
