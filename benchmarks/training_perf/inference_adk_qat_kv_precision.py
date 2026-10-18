"""CPU-only FP8 KV mathematical screen against original BF16 represented inputs."""
import argparse
import json
from pathlib import Path

from inference_adk_qat_attention_probe import sha


def attention(query,key,value,rows,scale):
    import torch
    scores=(query @ key.t())*scale
    mask=torch.arange(len(key))[None,:]<=rows[:,None]
    return (scores.masked_fill(~mask,float('-inf')).softmax(-1) @ value).permute(1,0,2).flatten(1)


def quantized(values,scale):
    import torch
    # Native-style saturation/FP32 quantization. FP64 dequantization deliberately
    # omits GPU accumulator/dequantization error: only a mathematical screen.
    return (values.float()/scale).clamp(-448,448).to(torch.float8_e4m3fn).double()*scale


def main(spec,output):
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    from inference_adk_qat_attention_numeric import reference
    from inference_adk_qat_bf16_budget import metrics
    from inference_adk_qat_numeric import error_metrics
    if torch.cuda.is_initialized():raise ValueError('CPU precision screen initialized CUDA')
    if any(sha(p)!=digest for p,digest in spec['source_sha256'].items()):
        raise ValueError('Prospective source/input contract changed')
    values=torch.tensor([[-900.,-.5,0.,1.,900.]],dtype=torch.float32)
    assert quantized(values,1.).flatten().tolist()==[-448.,-.5,0.,1.,448.]
    key=torch.tensor([[1.],[-1.]],dtype=torch.float64)
    assert float(attention(torch.zeros((1,1,1),dtype=torch.float64),key,key,torch.tensor([1]),1.))==0.
    assert float(attention(torch.zeros((1,1,1),dtype=torch.float64),key,key,torch.tensor([0]),1.))==1.
    output.mkdir(parents=True,exist_ok=False)
    capture=Path(spec['capture']);manifest=json.loads((capture/'manifest.json').read_text())
    if sha(capture/'projection_inputs.safetensors')!=manifest['tensor_file_sha256']:
        raise ValueError('Original protected captured bytes changed')
    globals_=[(name,meta) for name,meta in manifest['attention'].items() if meta['sliding_window'][0]==-1]
    if len(globals_)!=1:raise ValueError('Require original global14 capture')
    name,meta=globals_[0]
    if (meta['head_size'],meta['num_heads'],meta['num_kv_heads'],meta['logits_soft_cap'])!=(512,8,1,0.):
        raise ValueError('Original global attention geometry changed')
    with safe_open(capture/'projection_inputs.safetensors',framework='pt',device='cpu') as file:
        q,k,v=[file.get_tensor(name+'.'+part) for part in ['q','k','v']]
        native=file.get_slice(name+'.output')[len(k)-64:len(k)]
    if len(k)!=31485:raise ValueError('Require the original complete31485-token prefix')
    rows=torch.arange(len(k)-64,len(k));query=q[rows].reshape(64,8,512).permute(1,0,2).double()
    key,value=k.double(),v.double();exact=attention(query,key,value,rows,meta['scale'])
    if not torch.allclose(exact,reference(q,k,v,rows,meta),rtol=1e-12,atol=1e-14):
        raise ValueError('Original independent FP64 attention oracle mismatch')
    native_error=metrics(exact,native);reports=[];saved=dict(rows=rows,FP64=exact,native=native)
    prefix=int(rows.min())
    for policy in ['unit','past_prefix_amax']:
        # Freeze scales before the first evaluated query. Later query/future
        # keys, answers and reference output errors do not select these scales.
        ks=1. if policy=='unit' else float((key[:prefix].abs().max()/448).float())
        vs=1. if policy=='unit' else float((value[:prefix].abs().max()/448).float())
        k8,v8=quantized(key,ks),quantized(value,vs)
        for choice,keys,values in [('K_only',k8,value),('V_only',key,v8),('KV',k8,v8)]:
            result=attention(query,keys,values,rows,meta['scale']).to(torch.bfloat16)
            error=metrics(exact,result);difference=error_metrics(native.double(),result)
            passed=bool(native_error['passed'] and error['passed'] and difference['normalized_RMS_error']<=.015625)
            row=dict(scale_policy=policy,precision=choice,k_scale=ks,v_scale=vs,
                calibration_prefix_tokens=prefix if policy!='unit' else None,passed=passed,
                error=error,candidate_to_native=difference,
                prospective_cache_byte_fraction=.5 if choice=='KV' else .75)
            reports.append(row);saved[policy+'.'+choice]=result
            with (output/'cases.jsonl').open('a') as stream:stream.write(json.dumps(row)+'\n')
    result=dict(CPU_scalar_controls_passed=True,independent_FP64_oracle_matched=True,
        GPU_initialized=torch.cuda.is_initialized(),captured_tokens=len(k),query_positions=rows.tolist(),
        original_capture_tensor_sha256=manifest['tensor_file_sha256'],native_error=native_error,cases=reports,
        any_mathematical_feasibility_passed=any(r['passed'] for r in reports),
        scope='CPU mathematical screen only on one global14 controlled-retrieval capture,64 near32K queries/all4096 '
        'output columns. Original BF16 Q/K/V define the unchanged FP64 reference and V31 error budget. '
        'FP8 E4M3 K/V rounding with two predeclared scale policies; first-query past prefix sets amax scales, '
        'then freezes them. Asymmetric K/V cases are diagnoses, not claims of supported native cache layouts. '
        'FP64 dequantization/attention omits GPU arithmetic errors. No model checkpoint changed or new weights saved. '
        'Passing this screen does not qualify kernels, other layers, ADK accuracy, bandwidth or MFU.')
    save_file(saved,output/'samples.safetensors')
    (output/'completion.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps([dict(policy=r['scale_policy'],precision=r['precision'],passed=r['passed'],
        normalized_RMS=r['error']['normalized_RMS_error']) for r in reports],indent=2))
    assert not torch.cuda.is_initialized()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--spec',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args();main(json.loads(args.spec.read_text()),args.output)
