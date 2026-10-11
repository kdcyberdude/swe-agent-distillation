"""Default-off CPU FP32 shrink reference; arrays require a separate root permit."""
import math
import sys

K=5376
RANK=32
CHUNKS=(1024,603)
TILE_ROWS=8
U32=2**-24
UBF16=2**-8
ETA32=2**-149
ETABF16=2**-133


def require(ok,message):
    if not ok:raise ValueError(message)


def gamma(n):
    require(type(n) is int and 0<=n and n*U32<1,'Finite source-derived FP32 gamma')
    return n*U32/(1-n*U32)


def reference_policy(k=K):
    require(type(k) is int and k>0,'Positive contraction dimension')
    height=(k-1).bit_length()
    return dict(reference='CPU FP32 exact represented BF16 products and deterministic balanced addition tree; no BLAS/TF32/FP64',
        K=k,tree_height=height,u_FP32=U32,u_BF16=UBF16,gamma_reference=gamma(height),
        reference_absolute_bound='gamma_h/(1-gamma_h) * computed_sum_abs_products; upward-rounded FP32 bound',
        conditional_native_bound='(gamma_K * true_sum_abs_products + reference_error) * (1+u_BF16) + u_BF16*abs(reference) + eta_BF16/2',
        native_bound_applicable=False,approved_operation_acceptance_threshold=None,
        missing_native_contract='Actual kernel/accumulator, reduced-precision reduction flags and RN/underflow behavior must be witnessed before the conditional native bound is an acceptance gate.',
        whole_gradient_acceptance_threshold=None,all_qualification_held=True)


def pairwise(np,values):
    """Each pair is an explicit FP32 addition; odd last values are copied."""
    while values.shape[-1]>1:
        n=values.shape[-1];pairs=n//2
        reduced=np.add(values[...,:2*pairs:2],values[...,1:2*pairs:2],dtype=np.float32)
        values=np.concatenate((reduced,values[...,-1:]),axis=-1) if n%2 else reduced
    return values[...,0]


def _compute(np,x,a):
    require(sys.byteorder=='little','Exact little-endian represented-bit interpretation')
    require(x.ndim==a.ndim==2 and x.shape[1]==a.shape[1] and x.dtype==a.dtype==np.float32,
            'FP32 two-dimensional represented operands')
    require(bool(np.isfinite(x).all()) and bool(np.isfinite(a).all()),'Finite represented inputs')
    require(bool(((x.view(np.uint32)&np.uint32(65535))==0).all())
            and bool(((a.view(np.uint32)&np.uint32(65535))==0).all()),'Exactly represented BF16 bits in FP32')
    nonzero_x=np.abs(x[x!=0]);nonzero_a=np.abs(a[a!=0])
    if nonzero_x.size and nonzero_a.size:
        # Scalar operations on BF16 values are exact dyadic range guards, not FP64 arrays.
        require(float(nonzero_x.min())*float(nonzero_a.min())>=2**-126,
                'Reference product underflow/FTZ applicability held')
        require(x.shape[1]*float(nonzero_x.max())*float(nonzero_a.max())<2**127,
                'Reference product/addition overflow applicability held')
    k=x.shape[1];height=(k-1).bit_length();g=gamma(height)
    coefficient=np.nextafter(np.float32(g/(1-g)),np.float32(math.inf))
    result=np.empty((x.shape[0],a.shape[0]),dtype=np.float32)
    radius=np.empty_like(result)
    for begin in range(0,x.shape[0],TILE_ROWS):
        part=x[begin:begin+TILE_ROWS]
        products=np.multiply(part[:,None,:],a[None,:,:],dtype=np.float32)
        absolute_sum=pairwise(np,np.abs(products))
        result[begin:begin+len(part)]=pairwise(np,products)
        radius[begin:begin+len(part)]=np.nextafter(
            np.multiply(absolute_sum,coefficient,dtype=np.float32),np.float32(math.inf))
    require(bool(np.isfinite(result).all()) and bool(np.isfinite(radius).all()),'Finite reference and error bounds')
    return result,radius


def _round_bf16(np,value):
    bits=value.view(np.uint32)
    rounded=(bits+np.uint32(32767)+((bits>>np.uint32(16))&np.uint32(1)))&np.uint32(4294901760)
    return rounded.view(np.float32)


def compare_chunk(np,control_X,candidate_X,control_A,candidate_A,control_Z,candidate_Z):
    """Called only on independently source/header/hash-admitted root operands."""
    require(control_X.shape==candidate_X.shape and control_X.shape in ((1,1024,K),(1,603,K)),
            'Exact original example4 chunk shape')
    require(control_A.shape==candidate_A.shape==(RANK,K),'Exact source A shape')
    require(control_Z.shape==candidate_Z.shape==(1,control_X.shape[1],RANK),'Exact source Z shape')
    require(bool(np.array_equal(control_X,candidate_X)) and bool(np.array_equal(control_A,candidate_A)),
            'A common reference requires identical represented X/A')
    ref,radius=_compute(np,control_X.reshape(-1,K),control_A)
    low=np.nextafter(np.subtract(ref,radius,dtype=np.float32),np.float32(-math.inf))
    high=np.nextafter(np.add(ref,radius,dtype=np.float32),np.float32(math.inf))
    bf_low=_round_bf16(np,low);bf_high=_round_bf16(np,high)
    require(bool(np.isfinite(bf_low).all()) and bool(np.isfinite(bf_high).all()),'Finite BF16 reference rounding interval')
    rows={}
    for arm,z in (('control',control_Z),('candidate',candidate_Z)):
        require(z.dtype==np.float32 and bool(np.isfinite(z).all())
                and bool(((z.view(np.uint32)&np.uint32(65535))==0).all()),'Finite captured represented BF16 Z')
        value=z.reshape(ref.shape);delta=np.abs(np.subtract(value,ref,dtype=np.float32))
        ordered=np.sort(delta.reshape(-1))
        quantiles=[float(ordered[(int(value.size)-1)*p//100]) for p in (50,95,99,100)]
        rows[arm]=dict(count=int(value.size),max_abs_error_to_FP32_reference=float(delta.max()),
            error_abs_p50_p95_p99_max=quantiles,
            coordinates_outside_ideal_BF16_rounding_interval=int(((value<bf_low)|(value>bf_high)).sum()),
            outside_interval_is_native_error_verdict=False,numerical_qualified=False)
    return dict(shape=list(control_Z.shape),common_represented_X_A_exact=True,
        reference_error_bound_max=float(radius.max()),
        unambiguous_ideal_BF16_rounding_coordinates=int((bf_low==bf_high).sum()),
        policy=reference_policy(),arms=rows,qualification_held=True,
        interpretation='Shrink contraction only. Original B=0 means Z differences cannot cause the independent base-output forward difference.')


def numpy_smoke(np):
    """Root CPU-only preflight before any actual payload read."""
    x=np.array([[1,2,3],[-1,0,1]],dtype=np.float32)
    a=np.array([[1,1,1],[2,-1,1]],dtype=np.float32)
    value,bound=_compute(np,x,a)
    require(bool(np.array_equal(value,np.array([[6,3],[0,-1]],dtype=np.float32)))
            and bool((bound>=0).all()),'Tiny actual NumPy reference implementation')
    require(float(np.multiply(np.float32(2**-70),np.float32(2**-70),dtype=np.float32))==2**-140,
            'Actual CPU FP32 subnormal multiply; no FTZ')
    ties=np.array([1+2**-8,1+3*2**-8,-1-2**-8,-1-3*2**-8,0],dtype=np.float32)
    require(bool(np.array_equal(_round_bf16(np,ties),np.array([1,1+2**-6,-1,-1-2**-6,0],dtype=np.float32))),
            'Actual BF16 round-to-nearest ties-to-even on both signs')
    return True


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__);parser.parse_args()
    print('DEFAULT_OFF_SAME_INPUT_CPU_FP32_Z_REFERENCE_ROOT_ARRAY_PERMIT_REQUIRED')
