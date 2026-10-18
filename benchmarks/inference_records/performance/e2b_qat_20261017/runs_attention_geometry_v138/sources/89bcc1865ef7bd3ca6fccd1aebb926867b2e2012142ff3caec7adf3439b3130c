"""CPU feasibility screen on original long-context QAT attention, no GPU candidate."""
import argparse
import json
from pathlib import Path

from inference_adk_qat_attention_probe import sha


def outputs(query,key,value,rows,scale):
    import torch
    scores=(query @ key.t())*scale
    mask=torch.arange(len(key))[None,:]<=rows[:,None]
    probabilities=scores.masked_fill(~mask,float('-inf')).softmax(-1)
    count=mask.sum(-1)[None,:,None]
    centered=scores-(scores*mask).sum(-1,keepdim=True)/count
    linear=(1+centered)*mask
    result=linear @ value/linear.sum(-1,keepdim=True)
    return probabilities @ value,result,probabilities,linear[mask[None].expand_as(linear)].min()


def main(spec,output):
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    from inference_adk_qat_attention_numeric import reference
    from inference_adk_qat_bf16_budget import metrics
    from inference_adk_qat_numeric import error_metrics
    assert not torch.cuda.is_initialized()
    if any(sha(p)!=digest for p,digest in spec['source_sha256'].items()):
        raise ValueError('Feasibility source/prospective input contract changed')
    output.mkdir(parents=True,exist_ok=False)
    # Independent closed-form controls precede the retained-data calculation.
    key=torch.tensor([[1.],[-1.]],dtype=torch.float64)
    for x in (0.,.01):
        query=torch.tensor([[[x]]],dtype=torch.float64)
        exact,linear,probabilities,minimum=outputs(query,key,key,torch.tensor([1]),1.)
        assert abs(float(exact)-float(torch.tanh(torch.tensor(x,dtype=torch.float64))))<1e-15
        assert abs(float(linear)-x)<1e-15
        assert abs(float(probabilities.sum())-1.)<1e-15 and minimum>=0
    exact,linear,probabilities,_=outputs(torch.tensor([[[10.]]],dtype=torch.float64),
        key,key,torch.tensor([0]),1.)
    assert float(exact)==float(linear)==1. and probabilities.flatten().tolist()==[1.,0.]
    capture=Path(spec['capture']);manifest=json.loads((capture/'manifest.json').read_text())
    if sha(capture/'projection_inputs.safetensors')!=manifest['tensor_file_sha256']:
        raise ValueError('Original long-context represented-input bytes changed')
    global_layers=[(name,meta) for name,meta in manifest['attention'].items() if meta['sliding_window'][0]==-1]
    if len(global_layers)!=1:raise ValueError('Require one original global attention capture')
    name,meta=global_layers[0]
    if (meta['head_size'],meta['num_heads'],meta['num_kv_heads'],meta['logits_soft_cap'])!=(512,8,1,0.):
        raise ValueError('Original global attention layout changed')
    with safe_open(capture/'projection_inputs.safetensors',framework='pt',device='cpu') as file:
        q,k,v=[file.get_tensor(name+'.'+part) for part in ['q','k','v']]
        native=file.get_slice(name+'.output')[len(k)-64:len(k)]
    n=len(k)
    if n!=31485:raise ValueError('Require the full original31485-token capture')
    rows=torch.arange(n-64,n);query=q[rows].reshape(64,8,512).permute(1,0,2).double()
    key,value=k.double(),v.double()
    exact,linear,probabilities,minimum=outputs(query,key,value,rows,meta['scale'])
    exact=exact.permute(1,0,2).reshape(64,4096)
    independent=reference(q,k,v,rows,meta)
    if not torch.allclose(exact,independent,rtol=1e-12,atol=1e-14):
        raise ValueError('CPU attention differs from original independent FP64 oracle')
    def distribution(x):
        x=x.flatten().double();return dict(min=float(x.min()),median=float(x.median()),
            p95=float(x.quantile(.95)),max=float(x.max()))
    entropy=-(probabilities*probabilities.clamp_min(1e-300).log()).sum(-1)
    masses={str(count):distribution(probabilities.topk(count,dim=-1).values.sum(-1))
            for count in [1,16,64,128,256,1024]}
    weights,indices=probabilities.topk(128,dim=-1);weights=weights/weights.sum(-1,keepdim=True)
    # Limit temporary gathers to one head; oracle ranking is an optimistic
    # feasibility control, not an available cheap retrieval algorithm.
    top=torch.stack([(weights[h,:,:,None]*value[indices[h]]).sum(-2) for h in range(8)])
    top=top.permute(1,0,2).reshape(64,4096).to(torch.bfloat16)
    linear=linear.permute(1,0,2).reshape(64,4096).to(torch.bfloat16)
    native_error=metrics(exact,native);linear_error=metrics(exact,linear);top_error=metrics(exact,top)
    linear_to_native=error_metrics(native.double(),linear);top_to_native=error_metrics(native.double(),top)
    scores=(query @ key.t())*meta['scale']
    result=dict(CPU_scalar_controls_passed=True,independent_FP64_oracle_matched=True,
        captured_tokens=n,query_positions=rows.tolist(),query_heads=8,head_size=512,
        original_capture_tensor_sha256=manifest['tensor_file_sha256'],
        score_std=distribution(scores.std(-1)),query_L2_norm=distribution(query.norm(dim=-1)),
        key_L2_norm=distribution(key.norm(dim=-1)),effective_attention_keys=distribution(entropy.exp()),
        exact_topK_probability_mass=masses,oracle_top128_error=top_error,
        native_error=native_error,oracle_top128_to_native=top_to_native,linear_to_native=linear_to_native,
        centered_first_order_minimum_weight=float(minimum),centered_first_order_error=linear_error,
        centered_first_order_positive_weights=bool(minimum>=0),
        linear_feasibility_passed=bool(native_error['passed'] and minimum>=0 and linear_error['passed']
            and linear_to_native['normalized_RMS_error']<=.015625),
        sparse_oracle_feasibility_passed=bool(native_error['passed'] and top_error['passed']
            and top_to_native['normalized_RMS_error']<=.015625),
        GPU_initialized=torch.cuda.is_initialized(),
        scope='CPU-only optimistic mathematical screen of64 original near32K queries/all4096 output columns, '
        'one global14 controlled-retrieval capture, not an ADK actor or all model layers. '
        'Original BF16 represented inputs, causal mask, scale and fixed V31 computation budget. '
        'Oracle top128 uses full exact scores and therefore gives no retrieval-cost or speed claim. '
        'Centered first-order weights test a possible moment formulation, not TaylorShift or unchanged architecture. '
        'Neither passing approximation is numerically/kernel/model-quality qualified. No model or serving setting changed.')
    save_file(dict(rows=rows,FP64=exact,native=native,linear=linear,oracle_top128=top),output/'samples.safetensors')
    (output/'completion.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ['score_std','effective_attention_keys','linear_feasibility_passed',
        'sparse_oracle_feasibility_passed','centered_first_order_minimum_weight']},indent=2))
    assert not torch.cuda.is_initialized()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--spec',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    main(json.loads(args.spec.read_text()),args.output)
