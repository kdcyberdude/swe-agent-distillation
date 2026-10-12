"""Default-off large Gemma D512 offset/padding operation screen; no model load."""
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
CASES = [dict(name='cached_single_query', batch=1, Q=1, K=129, query_offset=128,
              valid_key_start=0, valid_key_end=129),
         dict(name='offset_padding', batch=1, Q=64, K=96, query_offset=32,
              valid_key_start=4, valid_key_end=92),
         dict(name='two_row_offset_padding', batch=2, Q=16, K=96, query_offset=80,
              valid_key_start=8, valid_key_end=94)]


def allowed_pairs(case):
    return [[case['valid_key_start'] <= k < case['valid_key_end']
             and k <= case['query_offset'] + q
             for k in range(case['K'])] for q in range(case['Q'])]


def validate_identity(expected_uuid, expected_sm, actual_uuid, actual_sm, count):
    assert expected_uuid.startswith('GPU-') and expected_sm in ((12, 0), (8, 9))
    assert actual_uuid.removeprefix('GPU-').lower() == expected_uuid.removeprefix('GPU-').lower()
    assert actual_sm == expected_sm and count == 1


def run(args):
    import torch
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
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(schema='baseline32k_large_D512_efficient_offset_operation_v1',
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
            long_case='Not repeated: retained Q32/KV4 causal31488 capability already passed on SM120 and SM89',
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
    def candidate(values, mask):
        q,k,v=[x.to('cuda').requires_grad_() for x in values[:3]]
        incoming=values[3].to('cuda');device_mask=mask.to('cuda')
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
            backward_node_type=type(repeated_k.grad_fn).__name__)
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
            metrics=[errors(x,r) for x,r in zip(outputs,ref)]
            row.update(metadata,errors=metrics,
                mask_absolute_query_start=case['query_offset'],mask_key_start=0,
                math_reference_max_score_elements=case['batch']*32*case['Q']*case['K'],
                passed=accuracy(metrics) and all(x['finite'] and x['relative_L2'] <= .01
                    and x['absolute_over_reference_RMS_quantiles'][-1] <= .25
                    for x in metadata['explicit_repeat_backward_sum_errors']))
            if index==1:
                again,repeatmeta=candidate(values,mask)
                report['repeat']=dict(passed=accuracy([errors(x,r) for x,r in zip(again,ref)]),
                    exact_equal=[torch.equal(x,y) for x,y in zip(again,outputs)],
                    differences=[errors(x,y) for x,y in zip(again,outputs)],
                    scope='One candidate repeat on same represented inputs; repeatability and accuracy separate')
            del values,outputs,ref,mask
            torch.cuda.empty_cache();publish()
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
