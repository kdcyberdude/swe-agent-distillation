"""Storage-free CPU45 descriptor/mask/conditioning proof; no framework import."""
import hashlib,importlib.util,json,math,os,resource,struct,sys,time
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
START=time.monotonic();HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
P="sft31-current-attention-centered-BF16-resume-20261010-"
checks={};read_bytes=0
def check(n,v):
    if not v: raise AssertionError(n)
    checks[n]=True
def pin(path):
    global read_bytes
    path=Path(path).resolve();b=path.read_bytes();read_bytes+=len(b)
    check("source_metadata_under16MiB",read_bytes<=16*2**20)
    return dict(path=str(path),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
candidate_pin=pin(HERE/(P+"candidate-v1.py"))
spec=importlib.util.spec_from_file_location("centered_candidate",candidate_pin["path"])
candidate=importlib.util.module_from_spec(spec);spec.loader.exec_module(candidate)
api=ROOT/"benchmarks/.venv/lib/python3.12/site-packages/torch/_C/_VariableFunctions.pyi"
api_pin=pin(api);source=api.read_text();fragment=source[source.index("    .. function:: mm(input, mat2, out_dtype"):source.index("    .. function:: mm(input, mat2, out_dtype")+1150]
check("actual_installed_CUDA_BF16_mm_FP32_output_schema",
    "Supported only on CUDA and for torch.float32" in fragment and
    "torch.float16/torch.bfloat16 input dtypes" in fragment and "out_dtype: _dtype" in fragment)
calls={"mm":0,"copy":0,"outer_add":0,"analytic_zero":0}
device=SimpleNamespace(type="cuda")
def broadcast(a,b):
    out=[]
    for x,y in zip(reversed(a),reversed(b)):
        if x!=y and x!=1 and y!=1: raise ValueError("Shape broadcast")
        out.append(max(x,y))
    longer=a if len(a)>len(b) else b
    return tuple(longer[:abs(len(a)-len(b))])+tuple(reversed(out))
class Descriptor:
    def __init__(self,shape,dtype="bf16"): self.shape=tuple(shape);self.dtype=dtype;self.device=device
    def __getitem__(self,key):
        if not isinstance(key,tuple):key=(key,)
        out=[];axis=0
        for k in key:
            if k is None:out.append(1);continue
            n=self.shape[axis];axis+=1
            if isinstance(k,slice):out.append(len(range(*k.indices(n))))
            elif type(k) is int:check("integer_index_bounds",0<=k<n)
            else:raise TypeError(k)
        return Descriptor(tuple(out)+self.shape[axis:],self.dtype)
    def __setitem__(self,key,value):
        check("only_analytic_zero_assignment",value==0 and key==(slice(None),0,slice(None)))
        calls["analytic_zero"]+=1
    def reshape(self,*shape):
        check("reshape_elements",math.prod(self.shape)==math.prod(shape))
        return Descriptor(shape,self.dtype)
    def transpose(self,a,b):
        s=list(self.shape);s[a],s[b]=s[b],s[a];return Descriptor(s,self.dtype)
    def unsqueeze(self,axis):
        s=list(self.shape);s.insert(axis,1);return Descriptor(s,self.dtype)
    def to(self,dtype):return Descriptor(self.shape,dtype)
    def float(self):return self.to("f32")
    def __add__(self,other):return self.binary(other)
    def __sub__(self,other):return self.binary(other)
    def __mul__(self,other):return self.binary(other)
    def binary(self,other):
        if type(other) in (float,int):return Descriptor(self.shape,self.dtype)
        return Descriptor(broadcast(self.shape,other.shape),"f32" if "f32" in (self.dtype,other.dtype) else self.dtype)
    def __le__(self,other):return Descriptor(broadcast(self.shape,other.shape),"bool")
    def __gt__(self,other):return Descriptor(broadcast(self.shape,other.shape),"bool")
    def __and__(self,other):return Descriptor(broadcast(self.shape,other.shape),"bool")
    def __invert__(self):return Descriptor(self.shape,"bool")
    def masked_fill(self,mask,value):
        check("FP32_probability_mask_descriptor",self.dtype=="f32" and mask.dtype=="bool" and broadcast(self.shape,mask.shape)==self.shape and value==-float("inf"))
        return Descriptor(self.shape,self.dtype)
    def softmax(self,dim):
        check("FP32_probability_descriptor",self.dtype=="f32" and dim==-1)
        return Descriptor(self.shape,self.dtype)
    def sum(self,dim,keepdim):
        check("consistent_delta_FP32_reduce",self.dtype=="f32" and dim==-1 and keepdim)
        return Descriptor(self.shape[:-1]+(1,),"f32")
    def copy_(self,other):
        check("complete_output_slice_shape",self.shape==other.shape);calls["copy"]+=1;return self
    def add_(self,other):
        check("FP32_outer_KV_add_shape_dtype",self.shape==other.shape and self.dtype==other.dtype=="f32")
        calls["outer_add"]+=1;return self
class Torch:
    bfloat16="bf16";float32="f32"
    backends=SimpleNamespace(cuda=SimpleNamespace(matmul=SimpleNamespace(allow_tf32=False,
        allow_bf16_reduced_precision_reduction=False,allow_fp16_reduced_precision_reduction=False)))
    @staticmethod
    def are_deterministic_algorithms_enabled():return False
    @staticmethod
    def is_deterministic_algorithms_warn_only_enabled():return False
    @staticmethod
    def mm(a,b,*,out_dtype):
        check("actual_bound_mm_descriptor_BF16_FP32",a.dtype==b.dtype=="bf16" and out_dtype=="f32"
            and len(a.shape)==len(b.shape)==2 and a.shape[1]==b.shape[0])
        calls["mm"]+=1;return Descriptor((a.shape[0],b.shape[1]),"f32")
    @staticmethod
    def empty(shape,*,dtype,device):return Descriptor(shape,dtype)
    @staticmethod
    def zeros_like(x,*,dtype):return Descriptor(x.shape,dtype)
    @staticmethod
    def arange(start,end,*,device):return Descriptor((end-start,),"i64")
torch=Torch()
try:candidate.create(torch)
except RuntimeError:check("default_off",True)
else:raise AssertionError("Default off")
owned=candidate.create(torch,enabled=True)
q,k,v,go=Descriptor((1,32,1924,256)),Descriptor((1,16,1924,256)),Descriptor((1,16,1924,256)),Descriptor((1,1924,32,256))
y=owned.forward(q,k,v);grads=owned.vjp(q,k,v,go)
check("actual_callable_descriptors_execute_forward_VJP",
    y.shape==go.shape and [x.shape for x in grads]==[q.shape,k.shape,v.shape] and all(x.dtype=="bf16" and x.device is device for x in grads))
check("actual_source_mm_ledger",owned.ledger==dict(forward_mm=96,backward_mm=384,FP32_output_mm=480,
    BF16_input_mm=480,analytic_one_key_rows=32,KV_group_adds=64,outer_KV_adds=64))
check("actual_descriptor_copy_add_zero_counts",calls==dict(mm=480,copy=64,outer_add=64,analytic_zero=16))
check("no_replica_or_training_integration_claim",owned.replicas==1 and not owned.training_integration_ready and owned.common_forward_changed)
check("original_reverse_query_key_intervals",candidate.blocks()==[(0,1024,0),(1024,1924,1)] and candidate.blocks(True)==[(1024,1924,1),(0,1024,0)])
check("absolute_causal_window_one_key_only",candidate.valid_count(0)==1 and candidate.valid_count(1)==2 and candidate.valid_count(1024)==1024 and not candidate.allowed(1024,0) and candidate.allowed(1024,1) and not candidate.allowed(1024,1025))
check("no_chunk_start_or_whole_key_zeroing","ds[:,0,:] = 0" in Path(candidate_pin["path"]).read_text() and "if start == 0:" in Path(candidate_pin["path"]).read_text())
torch.backends.cuda.matmul.allow_tf32=True
try:owned.forward(q,k,v)
except ValueError:check("reject_changed_matmul_flags",True)
else:raise AssertionError("Flag guard")
torch.backends.cuda.matmul.allow_tf32=False
def f32(x):return Fraction.from_float(struct.unpack("f",struct.pack("f",float(x)))[0])
def bf16(x):
    bits=struct.unpack("I",struct.pack("f",float(x)))[0]
    rounded=(bits+0x7fff+((bits>>16)&1))&0xffff0000
    return Fraction.from_float(struct.unpack("f",struct.pack("I",rounded))[0])
x=Fraction(1)+Fraction(1,2**16);hi=bf16(x);lo=bf16(x-hi)
check("two_term_reconstructs_representative_FP32_scalar",hi+lo==x and bf16(x)!=x)
p0,p1=f32(Fraction(1)-Fraction(1,10**8)),f32(Fraction(1,10**8))
delta=f32(f32(p0*1)+f32(p1*2));centered=f32(p0*f32(Fraction(1)-delta))
check("FP32_centering_conditioning_hold_demonstrated",centered==0 and p1!=0)
conditioning=dict(scope="Scalar constructed descriptor, not retained-output evidence",
    FP32_subtraction_can_drop_small_nonzero_centered_derivative=True,
    no_tolerance_change=True,no_nearzero_zeroing=True,FP64_contractions=0,
    next_pivot_difference_method_required_if_same_policy_tail_failures_remain=True)
check("no_framework_or_tensor_imports",not any(n=="torch" or n.startswith(("torch.","numpy","triton","safetensors")) for n in sys.modules))
check("CPU45_CVDempty_math1_AS512",os.sched_getaffinity(0)=={45} and os.environ["CUDA_VISIBLE_DEVICES"]=="" and
    resource.getrlimit(resource.RLIMIT_AS)[0]==512*2**20 and all(os.environ[n]=="1" for n in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS")))
check("proof_wall_RSS_bounds",time.monotonic()-START<=90 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=512*1024)
dense_pairs=1024*1024+900*1923
out=dict(passed=True,checks=checks,candidate_source=candidate_pin,installed_mm_API_source=api_pin,
    actual_descriptor_ledger=owned.ledger,descriptor_calls=calls,conditioning=conditioning,
    math_scope="New common-forward/manual-VJP cohort; same candidate P algorithm recomputed, not stock SDPA P identity.",
    work_counts=dict(dense_query_key_pairs=dense_pairs,valid_pairs=1446400,
        all_mm_calls=480,forward_mm_calls=96,backward_mm_calls=384,
        ideal_forward_plus_VJP_dense_FLOP_proxy=12*32*256*dense_pairs,
        backward_QK_recompute_dense_FLOP_proxy=2*32*256*dense_pairs,
        residual_term_extra_dense_FLOP_proxy=8*32*256*dense_pairs,
        actual_dense_mm_FLOP_proxy=22*32*256*dense_pairs,
        useful_MFU_numerator="Original learner useful-FLOP accounting unchanged; dense/recompute/residual proxies are not additional useful credit."),
    source_metadata_bytes=read_bytes,elapsed_seconds=time.monotonic()-START,
    max_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,CPU=45,CVD="",AS_bytes=512*2**20,
    framework_imports=0,GPU_calls=0,tensor_reference_trace_reads=0,FP64_contractions=0,
    qualification={k:False for k in ("runtime","numerical","pilot","speedup","broader_quality","sustained_MFU")})
(HERE/(P+"proof-v1.json")).write_text(json.dumps(out,indent=2,sort_keys=True)+"\n")
print(json.dumps({k:out[k] for k in ("passed","elapsed_seconds","max_rss_KiB","source_metadata_bytes","actual_descriptor_ledger","conditioning")},sort_keys=True))
