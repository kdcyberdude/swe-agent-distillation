"""Actual flat kernel interpreted with scalars and new core bound to descriptors."""
import ast,hashlib,importlib.util,json,math,os,resource,struct,sys,time
from pathlib import Path
from types import SimpleNamespace
START=time.monotonic();H=Path(__file__).resolve().parent
P="sft31-current-attention-centered-BF16-fused-dS-pack-resume-20261010-"
checks,pins,cache={},{},{}
def check(name,ok):
    if not ok:raise AssertionError(name)
    checks[name]=True
def pin(p):
    p=str(p)
    if p not in cache:cache[p]=Path(p).read_bytes()
    check("bounded_source16MiB",sum(map(len,cache.values()))<=16*2**20)
    b=cache[p];d=dict(path=p,bytes=len(b),sha256=hashlib.sha256(b).hexdigest());pins[p]=d;return d
path=H/(P+"candidate-v1.py");pin(path)
spec=importlib.util.spec_from_file_location("owned_fused_ds_pack",path)
candidate=importlib.util.module_from_spec(spec);spec.loader.exec_module(candidate)
check("load_no_framework_import",not any(n=="torch" or n.startswith(("torch.","triton","numpy","safetensors")) for n in sys.modules))
try:candidate.create(None)
except RuntimeError:check("default_off_before_framework_and_source",True)
else:raise AssertionError("default_off")
def f32(x):return struct.unpack("<f",struct.pack("<f",x))[0]
def bits(x):return struct.unpack("<I",struct.pack("<f",x))[0]
def from_bits(x):return struct.unpack("<f",struct.pack("<I",x))[0]
def bf16(x):
    b=bits(x);return from_bits(((b+0x7fff+((b>>16)&1))>>16)<<16)
class Scalar:
    def __init__(self,value,dtype="f32"):self.value,self.dtype=value,dtype
    def to(self,dtype,fp_downcast_rounding=None):
        if dtype=="bf16":
            check("explicit_BF16_RTNE",fp_downcast_rounding=="rtne")
            return Scalar(bf16(self.value),"bf16")
        check("lossless_BF16_FP32_widen",dtype=="f32" and fp_downcast_rounding is None)
        return Scalar(self.value,"f32")
class Ptr:
    def __init__(self,data,offset=0):self.data,self.offset=data,offset
    def __add__(self,n):return Ptr(self.data,self.offset+n)
class Language:
    constexpr=object();float32="f32";bfloat16="bf16";lane=0
    def program_id(self,_):return 0
    def arange(self,a,b):return self.lane
    def load(self,p,mask,other):return Scalar(p.data[p.offset] if mask else other)
    def store(self,p,value,mask):
        if mask:p.data[p.offset]=value.value
    def where(self,condition,a,b):return Scalar(a) if condition else b
    def inline_asm_elementwise(self,asm,constraints,args,*,dtype,is_pure,pack):
        check("explicit_RN_independent_scalar_assembly",constraints=="=f,f,f" and dtype=="f32" and is_pure and pack==1 and all(x.dtype=="f32" for x in args))
        if asm=="sub.rn.f32 $0, $1, $2;":return Scalar(f32(args[0].value-args[1].value))
        if asm=="mul.rn.f32 $0, $1, $2;":return Scalar(f32(args[0].value*args[1].value))
        raise AssertionError(asm)
tl=Language();ns=dict(triton=SimpleNamespace(jit=lambda f:f),tl=tl)
exec(compile(candidate.KERNEL_SOURCE,str(path)+":scalar_interpretation","exec"),ns)
kernel=ns["_kernel"];scalar_results={}
samples=[(0.5,1.0,0.0),(0.75,from_bits(0x3f810000),1.0),
 (1.0,from_bits(0x3f808000),0.0),(1.0,from_bits(0x3f818000),0.0),
 (0.5,f32(1e-39),0.0),(0.0,-1.0,0.0),(1.0,-0.0,0.0),
 (0.25,from_bits(0x4c000001),from_bits(0x4c000000))]
for zero in (False,True):
    g,l,k=2,3,5;n=g*l*k
    ps=(71,19,2);gs=(83,23,3);ds=(17,4)
    pp,gg,dd,hh,ll={},{},{},{},{}
    expected={}
    for i in range(n):
        h,row,key=i//(l*k),(i//k)%l,i%k
        p,dp,delta=samples[i%len(samples)]
        pp[h*ps[0]+row*ps[1]+key*ps[2]]=p
        gg[h*gs[0]+row*gs[1]+key*gs[2]]=dp
        # One scalar delta per row; deliberately vary across heads and rows.
        dd[h*ds[0]+row*ds[1]]=samples[(h*l+row)%len(samples)][2]
    for i in range(n):
        h,row,key=i//(l*k),(i//k)%l,i%k
        p=pp[h*ps[0]+row*ps[1]+key*ps[2]]
        dp=gg[h*gs[0]+row*gs[1]+key*gs[2]]
        delta=dd[h*ds[0]+row*ds[1]]
        d=f32(p*f32(dp-delta));d=0.0 if zero and row==0 else d
        high=bf16(d);low=bf16(f32(d-high));expected[i]=(bits(high),bits(low))
    for i in range(n+2):
        tl.lane=i
        kernel(Ptr(pp),Ptr(gg),Ptr(dd),Ptr(hh),Ptr(ll),n,l,k,*ps,*gs,*ds,zero,BLOCK=256)
    check("strided_flat_scalar_exact_separate_rounding_"+str(zero),all((bits(hh[i]),bits(ll[i]))==expected[i] for i in range(n)))
    check("tail_mask_no_out_of_bounds_"+str(zero),len(hh)==len(ll)==n)
    check("only_absolute_first_row_zero_"+str(zero),not zero or all(bits(hh[i])==bits(ll[i])==0 for i in range(n) if (i//k)%l==0))
    scalar_results[str(zero)]=dict(lanes=n,shape=[g,l,k],P_stride=ps,dP_stride=gs,delta_stride=ds,exact_high_low_bits=True,masked_tail=2)
check("BF16_ties_even_both_parities",bits(bf16(from_bits(0x3f808000)))==0x3f800000 and bits(bf16(from_bits(0x3f818000)))==0x3f820000)
# Only three storage-free definitions from the frozen original proof; no suite.
base=H/"sft31-current-attention-centered-BF16-resume-20261010-proof-v1.py"
check("pinned_descriptor_definition_source",pin(base)["sha256"]=="646ed871962a2b1947fc21edd8220714572207133f5e49a394fbe58dee10200a")
defs=[n for n in ast.parse(cache[str(base)].decode()).body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in ("broadcast","Descriptor","Torch")]
check("no_inherited_suite_replay_three_defs",len(defs)==3)
calls=dict(mm=0,copy=0,outer_add=0,analytic_zero=0);device=SimpleNamespace(type="cuda")
dn=dict(check=check,calls=calls,device=device,SimpleNamespace=SimpleNamespace,math=math)
exec(compile(ast.Module(body=defs,type_ignores=[]),str(base)+":definitions_only","exec"),dn)
Descriptor,Torch=dn["Descriptor"],dn["Torch"]
Descriptor.numel=lambda self:math.prod(self.shape)
def stride(self):
    if hasattr(self,"_strides"):return self._strides
    out=[];step=1
    for v in reversed(self.shape):out.append(step);step*=v
    return tuple(reversed(out))
Descriptor.stride=stride
Torch.empty=staticmethod(lambda shape,*,dtype,device:Descriptor(shape,dtype))
launches=[]
class KernelStandin:
    def __getitem__(self,grid):
        def launch(*a,**kw):
            p,dp,delta,high,low,n,l,k,*rest=a
            check("new_launch_controls_disable_fusion_and_FTZ",kw==dict(BLOCK=256,num_warps=4,enable_fp_fusion=False,enable_reflect_ftz=False))
            check("new_launch_strides_shapes_and_BF16_outputs",grid==((n+255)//256,) and p.shape==dp.shape==high.shape==low.shape and p.dtype==dp.dtype==delta.dtype=="f32" and high.dtype==low.dtype=="bf16" and delta.shape==(*p.shape[:2],1) and rest==[*p.stride(),*dp.stride(),*delta.stride()[:2],l==1024])
            launches.append(dict(shape=list(p.shape),elements=n,query_start=0 if rest[-1] else 1024))
        return launch
candidate.bind_kernel=lambda:KernelStandin()
def nested_body(source,name):
    create=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=="create")
    return ast.dump(next(n for n in create.body if isinstance(n,ast.FunctionDef) and n.name==name),include_attributes=False)
results={}
for scope,G,KV,D in (("local",2,16,256),("global",8,4,512)):
    old=candidate.ancestor().render(scope);new=candidate.render(scope)
    check(scope+"_exact_whole_reusable_core_inverse",candidate.inverse(new,scope)==old)
    check(scope+"_same_FW_probability_mm_flags_geometry",all(nested_body(old,name)==nested_body(new,name) for name in ("forward","probability","mm","flags","validate")))
    check(scope+"_same_FP32_delta_reduction",new.count("delta = (p*dp).sum(dim=-1,keepdim=True)")==old.count("delta = (p*dp).sum(dim=-1,keepdim=True)")==1)
    check(scope+"_no_FP32_dS_tensor_or_zero_assignment", "ds = p*(dp-delta)" not in new and "ds[:,0,:] = 0" not in new)
    check(scope+"_same_absolute_query0_proof", "if valid_count(0) != 1:" in new and 'ledger["analytic_one_key_rows"] += '+str(G) in new)
    before=len(launches);calls.update(mm=0,copy=0,outer_add=0,analytic_zero=0)
    core=candidate.create(Torch,scope=scope,enabled=True)
    q=Descriptor((1,32,1924,D));k=Descriptor((1,KV,1924,D));v=Descriptor(k.shape);go=Descriptor((1,1924,32,D))
    y=core.forward(q,k,v);grad=core.vjp(q,k,v,go)
    expected_mm=480 if scope=="local" else 312
    check(scope+"_actual_bound_factory_FW_VJP_mm_count",calls["mm"]==core.ledger["FP32_output_mm"]==expected_mm and y.shape==(1,1924,32,D) and all(x.dtype=="bf16" for x in (y,*grad)))
    check(scope+"_actual_fused_launch_and_elements",core.fused_ledger==dict(launches=32 if scope=="local" else 8,elements=88936832 if scope=="local" else 88965632) and len(launches)-before==core.fused_ledger["launches"])
    check(scope+"_same_pack_calls_and_elements",core.pack_ledger==dict(forward_pack_calls=32 if scope=="local" else 8,backward_pack_calls=64 if scope=="local" else 16,forward_packed_elements=88936832 if scope=="local" else 88965632,backward_packed_elements=177873664 if scope=="local" else 177931264))
    check(scope+"_original_reverse_chunks",all(x["query_start"]==1024 for x in launches[before:before+(32 if scope=="local" else 8)//2]) and all(x["query_start"]==0 for x in launches[before+(32 if scope=="local" else 8)//2:]))
    pack=candidate.pointwise(Torch,KernelStandin(),scope)
    p=Descriptor((G,1024,1024),"f32");dp=Descriptor(p.shape,"f32");delta=Descriptor((G,1024,1),"f32")
    for name,pp,dd,step in (("query_start",p,delta,1),("BF16_input",Descriptor(p.shape,"bf16"),delta,0),("wrong_delta",p,Descriptor((G,1024,2),"f32"),0)):
        try:pack(pp,dp,dd,step)
        except ValueError:check(scope+"_reject_"+name,True)
        else:raise AssertionError(name)
    p._strides=(0,1924,1)
    try:pack(p,dp,delta,0)
    except ValueError:check(scope+"_reject_broadcast_or_negative_stride",True)
    else:raise AssertionError("stride")
    results[scope]=dict(ledger=core.ledger,pack_ledger=core.pack_ledger,fused_ledger=core.fused_ledger,original_source_sha256=hashlib.sha256(old.encode()).hexdigest(),transformed_source_sha256=hashlib.sha256(new.encode()).hexdigest(),whole_inverse=True)
# Installed primary source pins; source only, no Triton import or CUDA compilation.
B=Path("/home/kd/anaconda3/lib/python3.12/site-packages/triton")
for rel in ("__init__.py","backends/nvidia/compiler.py","language/core.py","language/semantic.py","runtime/jit.py"):pin(B/rel)
compiler=cache[str(B/"backends/nvidia/compiler.py")].decode();semantic=cache[str(B/"language/semantic.py")].decode()
check("installed_Triton3_6_and_backend_fmad_false", "__version__ = '3.6.0'" in cache[str(B/"__init__.py")].decode() and '["--fmad=false"]' in compiler and "opt.enable_fp_fusion" in compiler)
check("installed_BF16_RTNE_and_inlineasm_API", "ir.ROUNDING_MODE.RTNE" in semantic and "def inline_asm_elementwise(" in cache[str(B/"language/core.py")].decode())
check("no_framework_GPU_compile_payload",not any(n=="torch" or n.startswith(("torch.","triton","numpy","safetensors")) for n in sys.modules))
check("CPU45_emptyCVD_math1_AS4GiB",os.sched_getaffinity(0)=={45} and os.environ.get("CUDA_VISIBLE_DEVICES")=="" and resource.getrlimit(resource.RLIMIT_AS)[0]==4*2**30 and all(os.environ[n]=="1" for n in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS")))
check("wall_under90s",time.monotonic()-START<90)
out=H/(P+"proof-v1.json");check("new_receipt_only",not out.exists())
receipt=dict(schema="fused_pointwise_ds_pack_source_scalar_descriptor_proof_v1",passed=True,checks_count=len(checks),checks=checks,scalar_kernel_results=scalar_results,actual_new_bound_descriptor_results=results,source_pins=pins,source_bytes=sum(map(len,cache.values())),inherited_suite_replays=0,framework_imports=0,GPU_calls=0,CUDA_compile_calls=0,tensor_reference_trace_reads=0,wall_seconds=time.monotonic()-START,host_peak_KiB=int(next(line.split()[1] for line in Path("/proc/self/status").read_text().splitlines() if line.startswith("VmHWM:"))),qualification={k:False for k in ("numerical","pilot","training_quality","speedup","sustained")},limits="Scalar interpretation proves indexing/RN operation order, not Triton/CUDA code generation or parity. Descriptor launch proves actual new bound source seam/counters/shape, not device math or fit.")
out.write_text(json.dumps(receipt,indent=2,sort_keys=True)+"\n")
print(json.dumps(dict(passed=True,checks_count=len(checks),wall_seconds=receipt["wall_seconds"],host_peak_KiB=receipt["host_peak_KiB"],source_bytes=receipt["source_bytes"])))
