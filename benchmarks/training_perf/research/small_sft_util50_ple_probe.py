"""Actual full32K frozen PLE replay: exact BF16 native output/input VJP and saved storage."""
import argparse,importlib.util,json,os,signal,time
from pathlib import Path


def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    signal.alarm(170)
    import torch
    from transformers import Gemma4ForConditionalGeneration
    from transformers.models.gemma4 import modeling_gemma4 as gemma
    torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.manual_seed(7);torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    torch.cuda.set_per_process_memory_fraction(20*2**30/torch.cuda.get_device_properties(0).total_memory)
    assert len(os.environ['CUDA_VISIBLE_DEVICES'].split(','))==1
    here=Path(__file__).resolve().parent;r=here.parents[2]
    model=Gemma4ForConditionalGeneration.from_pretrained(r/'models/gemma-4-E2B-it',dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True)
    text=model.model.language_model;text.requires_grad_(False);text.to('cuda');del model
    data=json.loads((here/'e2b-sft-32k-context-resume-20261011-long-e2b-v1.json').read_text())
    ids=torch.tensor(data['examples'][2]['input_ids'],device='cuda').unsqueeze(0)
    x=text.embed_tokens(ids).detach().requires_grad_(True);identity=text.get_per_layer_inputs(ids,x)
    g=torch.randn_like(identity);saved=[]
    def pack(t):saved.append(dict(address=t.untyped_storage().data_ptr(),bytes=t.untyped_storage().nbytes()));return t
    norm=load(here.parent/'small_sft_rmsnorm.py','ple_norm');replay=load(here/'small_sft_util50_ple_replay.py','ple_replay')
    with norm.binding(torch,gemma,enabled=True):
        with torch.autograd.graph.saved_tensors_hooks(pack,lambda t:t):expected=text.project_per_layer_inputs(x,identity)
        dx=torch.autograd.grad(expected,x,g)[0];native_saved=list(saved);saved.clear()
        with replay.binding(torch,gemma) as state:
            with torch.autograd.graph.saved_tensors_hooks(pack,lambda t:t):actual=text.project_per_layer_inputs(x,identity)
            candidate_saved=list(saved);actual_dx=torch.autograd.grad(actual,x,g)[0]
            assert torch.equal(actual,expected) and torch.equal(actual_dx,dx)
            assert state['calls']==1 and state['context_evaluations']==2
    assert all(v['bytes']==0 or v['address']==x.untyped_storage().data_ptr()for v in candidate_saved)
    a.output.mkdir(parents=True,exist_ok=True)
    result=dict(passed=True,exact_Y=True,exact_dX=True,tokens=x.shape[1],GPU_UUID=os.environ['CUDA_VISIBLE_DEVICES'],
      native_saved=native_saved,candidate_saved=candidate_saved,replay=state,
      scope='Actual pretrained frozen PLE, represented BF16 embeddings/identity/nonzero incoming, native fused RMS; replay arithmetic bit-exact. Full SFT integration and sustained timing remain required.')
    (a.output/'result.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
