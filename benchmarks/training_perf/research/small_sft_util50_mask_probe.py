"""Exact GPU comparison with HF's full32K dense causal512 masks for all six documents."""
import argparse,importlib.util,json,os,signal,time
from pathlib import Path


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    signal.alarm(110)
    import torch
    from torch.utils.checkpoint import checkpoint
    from transformers.models.gemma4 import modeling_gemma4 as gemma
    torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.cuda.set_device(0)
    assert len(os.environ['CUDA_VISIBLE_DEVICES'].split(','))==1
    torch.cuda.set_per_process_memory_fraction(8*2**30/torch.cuda.get_device_properties(0).total_memory)
    here=Path(__file__).resolve().parent;r=here.parents[2]
    config=gemma.Gemma4TextConfig(**json.loads((r/'models/gemma-4-E2B-it/config.json').read_text())['text_config'])
    config._attn_implementation='sdpa'
    path=here/'small_sft_util50_compact_mask.py';spec=importlib.util.spec_from_file_location('compact_mask',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    cases=[];a.output.mkdir(parents=True,exist_ok=True)
    for tokens in (32140,32101,32212,32142,32078,32157):
        started=time.monotonic()
        kwargs=dict(config=config,inputs_embeds=torch.empty(1,tokens,1536,device='cuda',dtype=torch.bfloat16),
          attention_mask=None,past_key_values=None,position_ids=torch.arange(tokens,device='cuda').unsqueeze(0))
        dense=gemma.create_sliding_window_causal_mask(**kwargs)
        with module.binding(torch,gemma) as state:
            compact=gemma.create_sliding_window_causal_mask(**kwargs)
            decoded=compact.to_dense()
            assert dense.shape==compact.shape and dense.dtype==compact.dtype==torch.bool
            assert torch.equal(dense,decoded)
            x=torch.randn(1,3,device='cuda',requires_grad=True)
            y=checkpoint(lambda z,m:z.sin()+m.values().sum()*0,x,compact,use_reentrant=False)
            assert torch.equal(torch.autograd.grad(y.sum(),x)[0],x.cos())
            cases.append(dict(tokens=tokens,passed=True,exact_equal_to_original_HF_mask=True,
              checkpoint_gradient_exact=True,mask=dict(state),seconds=time.monotonic()-started))
        del dense,decoded,compact,kwargs,x,y
    result=dict(passed=True,GPU_UUID=os.environ['CUDA_VISIBLE_DEVICES'],cases=cases,
       scope='Every original dense mask bit and sparse checkpoint replay verified on GPU; FlashAttention arithmetic unchanged; full SFT integration still required.')
    (a.output/'result.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
