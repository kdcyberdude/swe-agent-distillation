"""Owned bounded JIT metadata/pointwise parity prelude; framework supplied at runtime."""
import hashlib,os,re,struct,time
from pathlib import Path

def cache_bytes(path):
    files=[p for p in Path(path).rglob("*") if p.is_file()]
    sizes=[p.stat().st_size for p in files]
    if any(v>16*2**20 for v in sizes) or sum(sizes)>64*2**20:
        raise ValueError("Owned JIT cache16MiB file/64MiB total cap")
    return dict(files=len(files),bytes=sum(sizes))

class TrackedKernel:
    def __init__(self,kernel,torch,flags,expected_calls):
        self.kernel,self.torch,self.flags=kernel,torch,flags
        self.expected_calls=expected_calls
        self.environment=os.environ.get("TRITON_CACHE_DIR")
        if not self.environment:raise ValueError("Prelaunch owned Triton cache")
        self.stage="micro";self.calls=dict(micro=0,operation=0);self.compiled={}
    def __getitem__(self,grid):
        def launch(*args,**options):
            if self.flags(self.torch)!=[True,False,False,False,False]:
                raise ValueError("Actual fused launch inside strict five flags")
            if os.environ.get("TRITON_CACHE_DIR")!=self.environment:
                raise ValueError("Immutable owned prelaunch cache")
            if options!=dict(BLOCK=256,num_warps=4,enable_fp_fusion=False,enable_reflect_ftz=False):
                raise ValueError("Exact pointwise compiler options")
            begin=time.monotonic()
            compiled=self.kernel[grid](*args,**options)
            elapsed=time.monotonic()-begin
            m=compiled.metadata
            expected=sum(v*scale for v,scale in zip(self.torch.cuda.get_device_capability(),(10,1)))
            if (m.enable_fp_fusion or m.enable_reflect_ftz or m.num_warps!=4
                or m.target.backend!="cuda" or m.target.arch!=expected):
                raise ValueError("Actual target/compiler flags")
            if compiled.hash not in self.compiled:
                ptx=compiled.asm["ptx"]
                if (len(ptx.encode())>2**20 or ptx.count("sub.rn.f32")<2
                    or "mul.rn.f32" not in ptx or "cvt.rn.bf16" not in ptx
                    or re.search(r"\bfma[\w.]*\s",ptx)):
                    raise ValueError("Actual separate RN PTX and BF16 RTNE; no FMA")
                self.compiled[compiled.hash]=dict(stage_first_seen=self.stage,
                    first_call_host_seconds_including_compile_launch=elapsed,
                    PTX_sha256=hashlib.sha256(ptx.encode()).hexdigest(),
                    PTX_bytes=len(ptx.encode()),target_arch=expected,
                    enable_fp_fusion=False,enable_reflect_ftz=False,num_warps=4)
                if len(self.compiled)>3:raise ValueError("At most three JIT specializations")
            self.calls[self.stage]+=1
            return compiled
        return launch
    def report(self,complete):
        same=os.environ.get("TRITON_CACHE_DIR")==self.environment
        report=dict(calls=dict(self.calls),compiled_specializations=len(self.compiled),
            compiled=dict(self.compiled),cache_directory=self.environment,
            cache=cache_bytes(self.environment),cache_environment_unchanged=same,
            Triton_version="3.6.0",actual_PTX_check="separate RN sub/mul, BF16 RTNE, no FMA",
            compilation_scope="First calls outside second-operation profile; includes launch overhead, not isolated compile timing.")
        if complete and (not same or self.calls!=dict(micro=1,operation=self.expected_calls)
            or len(self.compiled)!=3):
            raise ValueError("One parity prelude, two query specializations and exact operation launches")
        return report

def prelude(torch,guard,flags,restore_flags,receipt):
    if flags(torch)!=[False]*5:raise ValueError("Prelude entry False5")
    receipt.clear();receipt.update(passed=False,elements=182,shape=[2,7,13],
        full_operation_credit=0,reference_calls=0,FP64_contractions=0,
        timing_scope="Before full operations/profiles; same admitted kernel object")
    primary=None;begin=time.monotonic()
    try:
        torch.use_deterministic_algorithms(True,warn_only=False)
        matmul=torch.backends.cuda.matmul
        matmul.allow_tf32=matmul.allow_bf16_reduced_precision_reduction=matmul.allow_fp16_reduced_precision_reduction=False
        if flags(torch)!=[True,False,False,False,False]:raise ValueError("Prelude actual strict flags")
        def f(bits):return struct.unpack("<f",struct.pack("<I",bits))[0]
        shape=(2,7,13);n=182
        delta_values=[0.0,0.0,1.0,16777216.0,0.0,0.0,f(0x006ce3ee)]
        patterns=[(1.0,f(0x3f808000)),(1.0,f(0x3f818000)),
            (0.5,f(0x000116c2)),(1.0,-0.0),(0.0,-1.0),(0.75,1.0),
            (0.25,f(0x4b800001)),(0.5,f(0x3f800001))]
        pv=[];gv=[]
        for h in range(2):
            for row in range(7):
                for key in range(13):
                    p,dp=patterns[key%len(patterns)]
                    pv.append(p);gv.append(dp)
        p=torch.empty_strided(shape,(256,32,2),dtype=torch.float32,device="cuda")
        dp=torch.empty_strided(shape,(300,39,3),dtype=torch.float32,device="cuda")
        delta=torch.empty_strided((2,7,1),(24,3,1),dtype=torch.float32,device="cuda")
        p.copy_(torch.tensor(pv,dtype=torch.float32,device="cuda").reshape(shape))
        dp.copy_(torch.tensor(gv,dtype=torch.float32,device="cuda").reshape(shape))
        delta.copy_(torch.tensor(delta_values*2,dtype=torch.float32,device="cuda").reshape(2,7,1))
        expected=p*(dp-delta)
        expected[:,0,:]=0
        expected_high=expected.to(torch.bfloat16)
        expected_low=(expected-expected_high.float()).to(torch.bfloat16)
        high=torch.empty(shape,dtype=torch.bfloat16,device="cuda")
        low=torch.empty(shape,dtype=torch.bfloat16,device="cuda")
        guard[((n+255)//256,)](p,dp,delta,high,low,n,7,13,
            *p.stride(),*dp.stride(),*delta.stride()[:2],True,
            BLOCK=256,num_warps=4,enable_fp_fusion=False,enable_reflect_ftz=False)
        finite=all(torch.isfinite(x).all().item() for x in (p,dp,delta,high,low))
        high_bits=torch.equal(high.view(torch.int16),expected_high.view(torch.int16))
        low_bits=torch.equal(low.view(torch.int16),expected_low.view(torch.int16))
        receipt.update(finite=finite,high_BF16_bits_equal=high_bits,low_BF16_bits_equal=low_bits,
            P_stride=list(p.stride()),dP_stride=list(dp.stride()),delta_stride=list(delta.stride()),
            masked_tail_lanes=74,corpus_cases=["ties_even","cancellation","subnormal","signed_zero","analytic_query0"])
        if not finite or not high_bits or not low_bits:raise ValueError("Pointwise eager represented high/low parity failed")
        receipt["passed"]=True
    except BaseException as error:
        primary=error;receipt["primary_error"]=dict(type=type(error).__name__,message=str(error));raise
    finally:
        errors=restore_flags(torch,[False]*5)
        receipt.update(secondary_flag_errors=errors,flags_restored=not errors and flags(torch)==[False]*5,
            host_seconds_outside_operation=time.monotonic()-begin)
        if (errors or flags(torch)!=[False]*5) and primary is None:
            raise RuntimeError("Prelude flag restoration")
    guard.stage="operation"
