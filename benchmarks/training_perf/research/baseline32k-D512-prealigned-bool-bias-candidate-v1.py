"""Default-off prealigned BF16 bias constructor and native efficient FW/BW screen."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import time
import traceback

LIMIT_SECONDS = 120
MAX_OUTPUT_BYTES = 32 * 2**20
MAX_GPU_BYTES = 2 * 2**30
TOLERANCES = dict(forward_relative_L2=.01, gradient_relative_L2=.02,
    maximum_absolute_error_over_reference_RMS=.25,
    FP32_reference_forward_relative_L2=1e-5,
    FP32_reference_gradient_relative_L2=1e-4)
CASES = [dict(name='aligned_K96', batch=1, Q=64, K=96, query_offset=32,
              valid_key_start=4, valid_key_end=92),
         dict(name='unaligned_K97', batch=2, Q=64, K=97, query_offset=33,
              valid_key_start=4, valid_key_end=93)]


def allowed_pairs(case):
    return [[case['valid_key_start'] <= k < case['valid_key_end']
             and k <= case['query_offset'] + q
             for k in range(case['K'])] for q in range(case['Q'])]


KERNEL_SOURCE=r"""
import triton
import triton.language as tl
@triton.jit
def _convert(M,Y,TOTAL:tl.constexpr,K:tl.constexpr,PAD:tl.constexpr,
 QP:tl.constexpr,HP:tl.constexpr,S0:tl.constexpr,S1:tl.constexpr,S2:tl.constexpr,S3:tl.constexpr,
 BLOCK:tl.constexpr=256):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    i64=i.to(tl.int64);col=i64%PAD;row=i64//PAD
    q=row%QP;h=(row//QP)%HP;b=row//(QP*HP)
    allowed=tl.load(M+b*S0+h*S1+q*S2+col*S3,(i64<TOTAL)&(col<K),other=0)
    value=tl.where(col<K,tl.where(allowed,0.,float('-inf')),0.)
    tl.store(Y+i64,value,i64<TOTAL)
"""

def layout(shape,strides):
    assert len(shape)==len(strides)==4 and all(type(x) is int and x>0 for x in shape)
    assert all(type(x) is int and x>=0 for x in strides)
    physical=tuple(1 if strides[i]==0 else shape[i] for i in range(3))+(shape[3],)
    padded=(shape[3]+7)//8*8
    output_stride=(physical[1]*physical[2]*padded,physical[2]*padded,padded,1)
    return physical,padded,output_stride

def create_bias(torch,triton):
    import linecache
    assert triton.__version__=='3.7.1'
    namespace={'__name__':'private_aligned_bool_bias_v1','__builtins__':__builtins__}
    filename=str(Path(__file__).resolve())+'::<bool_bias_kernel>'
    linecache.cache[filename]=(len(KERNEL_SOURCE),None,KERNEL_SOURCE.splitlines(True),filename)
    exec(compile(KERNEL_SOURCE,filename,'exec'),namespace)
    def convert(mask):
        assert mask.is_cuda and mask.dtype==torch.bool and mask.ndim==4 and not mask.requires_grad
        physical,padded,stride=layout(tuple(mask.shape),tuple(mask.stride()))
        count=physical[0]*physical[1]*physical[2]*padded
        assert count*2<=1024*2**20, 'Boundedoperation constructor<=1GiB; full31Kmodel integration held'
        backing=torch.empty(physical[:-1]+(padded,),device=mask.device,dtype=torch.bfloat16)
        compiled=namespace['_convert'][(triton.cdiv(count,256),)](mask,backing,count,physical[3],padded,
            physical[2],physical[1],*mask.stride(),num_warps=4,num_stages=1)
        result=backing[...,:physical[3]].expand(mask.shape)
        assert result.stride(-1)==1 and all(s%8==0 for s in result.stride()[:-1])
        assert result.untyped_storage().data_ptr()==backing.untyped_storage().data_ptr()
        convert.last_metadata=dict(logical_shape=list(mask.shape),physical_shape=list(backing.shape),
            input_stride=list(mask.stride()),output_stride=list(result.stride()),allocated_bytes=count*2,
            compiled_shared_bytes=compiled.metadata.shared,registers_per_thread=getattr(compiled,'n_regs',None),
            source_semantics='True->BF16+0, False->BF16-inf, inaccessiblepadding->+0; singleprealignedallocation')
        return result
    return convert


def validate_identity(expected_uuid, expected_sm, actual_uuid, actual_sm, count):
    assert expected_uuid.startswith('GPU-') and expected_sm in ((12, 0), (8, 9))
    assert actual_uuid.removeprefix('GPU-').lower() == expected_uuid.removeprefix('GPU-').lower()
    assert actual_sm == expected_sm and count == 1


def run(args):
    import torch,triton
    from torch.nn.attention import SDPBackend, sdpa_kernel

    began = time.monotonic()
    sm = tuple(int(x) for x in args.expected_sm.split('.'))
    assert os.environ['CUDA_VISIBLE_DEVICES'] == args.expected_uuid
    prop = torch.cuda.get_device_properties(0)
    actual_uuid = str(prop.uuid)
    validate_identity(args.expected_uuid, sm, actual_uuid, (prop.major, prop.minor),
                      torch.cuda.device_count())
    assert len(os.sched_getaffinity(0)) == 2
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(20261012)
    assert torch.version.git_version=='cf30153c4c131c8164ee7798e5022d810682e2cb'
    convert=create_bias(torch,triton)
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(schema='baseline32k_D512_prealigned_bool_bias_operation_v1',
        closed=False, passed=False, cases=[], reference_sanity=None, repeat=None,
        expected_UUID=args.expected_uuid, actual_UUID=actual_uuid,
        expected_SM=list(sm), actual_SM=[prop.major, prop.minor],
        torch_version=torch.__version__, device_name=prop.name,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        contract=dict(Hq=32, Hkv=4, head_dim=512, repeat_factor=8,
            scale=1.0, dropout=0.0, is_causal=False,
            mask='Explicit bool permitted pairs: key_absolute<=query_absolute and valid_key_range; broadcast [B,1,Q,K]',
            inputs='Same once-rounded BF16 q/k/v/dO; sequence-major source strides',
            reference='CPU FP32 explicit matmul/masked-softmax/matmul VJPs; independently checked against CPU FP64 on first new fixture',
            tolerances=TOLERANCES,
            long_case='No31K squaremask/score/referenceallocation; fullpipelinememory benefit remains unknown',
            scope='Primitive numerical/mask/grouped-gradient evidence only. No training, quality, MFU, bandwidth or speed qualification.'),
        bounds=dict(worker_seconds=LIMIT_SECONDS, maximum_GPU_allocated_bytes=MAX_GPU_BYTES,
                    maximum_output_bytes=MAX_OUTPUT_BYTES))
    def publish():
        raw=json.dumps(report, indent=2, allow_nan=False)+'\n'
        assert len(raw.encode()) < MAX_OUTPUT_BYTES
        temporary=args.output/'result.tmp';temporary.write_text(raw)
        os.replace(temporary, args.output/'result.json')
    def deadline():
        assert time.monotonic()-began < LIMIT_SECONDS, 'Bounded120s operation deadline'
    def reference(values, mask, dtype):
        q,k,v=[x.to(dtype).requires_grad_() for x in values[:3]]
        scores=q @ k.repeat_interleave(8,1).transpose(-2,-1)
        y=scores.masked_fill(~mask, float('-inf')).softmax(-1) @ v.repeat_interleave(8,1)
        gradients=torch.autograd.grad(y,(q,k,v),values[3].to(dtype))
        return [y.detach(),*[x.detach() for x in gradients]]
    def errors(candidate, ref):
        c=candidate.detach().to(device='cpu',dtype=torch.float64)
        r=ref.detach().double();delta=c-r
        norm=r.square().sum().sqrt().item();rms=r.square().mean().sqrt().item()
        scaled=delta.abs().reshape(-1)/max(rms,1e-30)
        quantiles=torch.quantile(scaled,torch.tensor([.5,.9,.99,.999,1.],dtype=torch.float64)).tolist()
        flat=int(scaled.argmax());coordinate=[];remainder=flat
        for width in reversed(r.shape):coordinate.insert(0,remainder%width);remainder//=width
        return dict(finite=bool(torch.isfinite(c).all()),
            relative_L2=delta.square().sum().sqrt().item()/max(norm,1e-30),
            absolute_over_reference_RMS_quantiles=quantiles,
            worst=dict(coordinate=coordinate, reference=r.reshape(-1)[flat].item(),
                       candidate=c.reshape(-1)[flat].item(), normalized_error=quantiles[-1]))
    def accuracy(metrics):
        return all(x['finite'] and x['relative_L2'] <= (TOLERANCES['forward_relative_L2'] if i==0
            else TOLERANCES['gradient_relative_L2']) and
            x['absolute_over_reference_RMS_quantiles'][-1] <= TOLERANCES['maximum_absolute_error_over_reference_RMS']
            for i,x in enumerate(metrics))
    def candidate(values, mask, prealigned=True):
        q,k,v=[x.to('cuda').requires_grad_() for x in values[:3]]
        incoming=values[3].to('cuda');original_mask=mask.to('cuda')
        device_mask=convert(original_mask) if prealigned else original_mask
        repeated_k=k.repeat_interleave(8,1);repeated_v=v.repeat_interleave(8,1)
        repeated_k.retain_grad();repeated_v.retain_grad()
        torch.cuda.synchronize();started=time.monotonic()
        with sdpa_kernel(backends=[SDPBackend.EFFICIENT_ATTENTION]):
            assert not torch.backends.cuda.math_sdp_enabled()
            assert not torch.backends.cuda.flash_sdp_enabled()
            assert not torch.backends.cuda.cudnn_sdp_enabled()
            y=torch.nn.functional.scaled_dot_product_attention(q,repeated_k,repeated_v,
                attn_mask=device_mask,is_causal=False,scale=1.0,dropout_p=0.0,enable_gqa=False)
            y.backward(incoming)
        torch.cuda.synchronize()
        outputs=[y.detach().cpu(),q.grad.cpu(),k.grad.cpu(),v.grad.cpu()]
        grouped=[x.grad.float().reshape(x.shape[0],4,8,x.shape[2],512).sum(2).to(torch.bfloat16).cpu()
                 for x in (repeated_k,repeated_v)]
        grouped_errors=[errors(x,r) for x,r in zip(grouped,outputs[2:])]
        meta=dict(seconds=time.monotonic()-started,
            timing_scope='Synchronized diagnostic native forward/backward plus gradient witness/copies; no throughput claim',
            original_KV_gradient_shapes=[list(k.grad.shape),list(v.grad.shape)],
            explicit_repeat_backward_sum_errors=grouped_errors,
            query_shape=list(q.shape),key_shape=list(k.shape),query_stride=list(q.stride()),key_stride=list(k.stride()),
            mask_shape=list(device_mask.shape),mask_dtype=str(device_mask.dtype),
            forced_backend='EFFICIENT_ATTENTION only; math/flash/cuDNN disabled',
            backward_node_type=type(repeated_k.grad_fn).__name__,
            mask_representation='prealigned_BF16additive' if prealigned else 'native_boolean',
            constructor_metadata=dict(convert.last_metadata) if prealigned else None,
            constructor_exact_values=bool(torch.equal(device_mask,torch.where(original_mask,
                torch.scalar_tensor(0.,device=q.device,dtype=torch.bfloat16),
                torch.scalar_tensor(float('-inf'),device=q.device,dtype=torch.bfloat16)))) if prealigned else None)
        assert torch.cuda.max_memory_allocated() <= MAX_GPU_BYTES
        return outputs,meta
    try:
        assert torch.cuda.mem_get_info()[0] > MAX_GPU_BYTES + 512*2**20
        torch.cuda.reset_peak_memory_stats()
        for index,case in enumerate(CASES):
            deadline();row=dict(case,passed=False);report['cases'].append(row)
            generator=torch.Generator(device='cpu').manual_seed(20261012+index)
            # Native sequence-major Q/KV tensors, viewed as [B,H,Q/K,D].
            shapes=[(case['batch'],case['Q'],32,512),
                    (case['batch'],case['K'],4,512),(case['batch'],case['K'],4,512),
                    (case['batch'],case['Q'],32,512)]
            values=[torch.randn(shape,generator=generator).to(torch.bfloat16).permute(0,2,1,3)
                    for shape in shapes]
            mask=torch.tensor(allowed_pairs(case),dtype=torch.bool)[None,None].expand(case['batch'],1,-1,-1)
            assert bool(mask.any(-1).all()), 'No all-masked query rows in this declared contract'
            ref=reference(values,mask,torch.float32)
            if index==0:
                high=reference(values,mask,torch.float64);sanity=[errors(x,r) for x,r in zip(ref,high)]
                sane=all(x['finite'] and x['relative_L2'] <=
                    (TOLERANCES['FP32_reference_forward_relative_L2'] if i==0 else
                     TOLERANCES['FP32_reference_gradient_relative_L2']) for i,x in enumerate(sanity))
                report['reference_sanity']=dict(passed=sane,errors=sanity,
                    scope='CPU verification-only FP64; no GPU FP64/model/learner offload')
                assert sane, 'Independent FP32 reference sanity failed; do not assess candidate'
            outputs,metadata=candidate(values,mask)
            native_outputs,native_metadata=candidate(values,mask,False)
            native_errors=[errors(x,r) for x,r in zip(native_outputs,ref)]
            metrics=[errors(x,r) for x,r in zip(outputs,ref)]
            row.update(metadata,errors=metrics,native_errors=native_errors,native_metadata=native_metadata,
                mask_absolute_query_start=case['query_offset'],mask_key_start=0,
                math_reference_max_score_elements=case['batch']*32*case['Q']*case['K'],
                passed=accuracy(metrics) and accuracy(native_errors) and metadata['constructor_exact_values'] and all(x['finite'] and x['relative_L2'] <= .01
                    and x['absolute_over_reference_RMS_quantiles'][-1] <= .25
                    for x in metadata['explicit_repeat_backward_sum_errors']))
            if index==1:
                again,repeatmeta=candidate(values,mask)
                report['repeat']=dict(passed=accuracy([errors(x,r) for x,r in zip(again,ref)]),
                    exact_equal=[torch.equal(x,y) for x,y in zip(again,outputs)],
                    differences=[errors(x,y) for x,y in zip(again,outputs)],
                    scope='One candidate repeat on same represented inputs; repeatability and accuracy separate')
            del values,outputs,native_outputs,ref,mask
            torch.cuda.empty_cache();publish()
        # Cheap source-equivalent allocation screen, not a full31K model run.
        deadline();memory_mask=torch.zeros((2,1,1024,4097),device='cuda',dtype=torch.bool)
        # Warm constructor compile outside allocation measurement.
        warm=convert(memory_mask);torch.cuda.synchronize();del warm;torch.cuda.empty_cache()
        def allocation(mode):
            torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();before=torch.cuda.memory_allocated()
            if mode=='native_source_equivalent':
                bias=torch.where(memory_mask,0.,torch.scalar_tensor(float('-inf'),device='cuda',dtype=torch.bfloat16))
                padded=torch.nn.functional.pad(bias,(0,7));out=padded[...,:4097]
            else:out=convert(memory_mask)
            torch.cuda.synchronize();peak=torch.cuda.max_memory_allocated()-before
            final=out.untyped_storage().nbytes();stride=list(out.stride())
            assert torch.cuda.max_memory_allocated()<=MAX_GPU_BYTES
            return dict(peak_added_Torch_bytes=peak,output_storage_bytes=final,output_stride=stride,
                scope='Constructor-only sourceequivalentwhere+pad control vsfusedprealigned allocation; notnativefullattention peak.'),out
        native_memory,native_bias=allocation('native_source_equivalent');del native_bias;torch.cuda.empty_cache()
        candidate_memory,aligned_bias=allocation('candidate')
        assert bool(torch.isneginf(aligned_bias).all())
        report['memory_screen']=dict(B=2,Hmask=1,Q=1024,K=4097,native=native_memory,candidate=candidate_memory,
            exact_false_to_negative_infinity=True,measured_native_full_SDPA_peak=None,
            expected_one_removed_unpadded_BF16_buffer_bytes=2*1024*4097*2,
            wholemodel_peak_reduction=None)
        del memory_mask,aligned_bias
        report['passed']=all(x['passed'] for x in report['cases']) and report['repeat']['passed']
    except BaseException as error:
        report.update(error=type(error).__name__+': '+str(error)[:4096],traceback=traceback.format_exc()[-4096:])
    finally:
        report.update(closed=True,seconds=time.monotonic()-began,
            max_Torch_allocated_bytes=torch.cuda.max_memory_allocated(),
            max_Torch_reserved_bytes=torch.cuda.max_memory_reserved(),
            closed_UTC=datetime.now(timezone.utc).isoformat())
        publish()
    print(json.dumps(dict(passed=report['passed'],result=str(args.output/'result.json'))))
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',action='store_true')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--expected-uuid')
    parser.add_argument('--expected-sm',choices=('12.0','8.9'))
    args=parser.parse_args()
    if args.run:
        assert args.output is not None and args.expected_uuid and args.expected_sm
        raise SystemExit(run(args))
    print('{"default_off":true,"GPU_calls":0,"framework_imports":0}')
