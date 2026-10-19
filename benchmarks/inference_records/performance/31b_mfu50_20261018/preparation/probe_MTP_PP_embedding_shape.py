"""CPU dimension witness using exact installed MTP method bodies, no weights.

The public non-QAT31B assistant metadata supplies widths1024/5376. This probe
does not establish which QAT assistant is compatible, or run the real decoder.
"""
import ast
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace as NS

import torch

ROOT=Path('/usr/local/lib/python3.12/dist-packages/vllm')


def method(relative,classname,name,namespace):
    path=ROOT/relative;tree=ast.parse(path.read_text())
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name==classname)
    function=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name==name)
    exec('from __future__ import annotations\n'+ast.unparse(function),namespace)
    return namespace[name],hashlib.sha256(path.read_bytes()).hexdigest()


def run():
    torch.set_num_threads(1);rows=[];sources={}
    for pp in (1,6):
        namespace=dict(torch=torch,get_pp_group=lambda:NS(world_size=pp))
        share,digest=method('v1/worker/gpu/spec_decode/gemma4/speculator.py','Gemma4Speculator','_share_embeddings',namespace)
        sources['v1/worker/gpu/spec_decode/gemma4/speculator.py']=digest
        embed,digest=method('model_executor/models/gemma4_mtp.py','Gemma4MultiTokenPredictor','embed_input_ids',namespace)
        forward,_=method('model_executor/models/gemma4_mtp.py','Gemma4MultiTokenPredictor','forward',namespace)
        sources['model_executor/models/gemma4_mtp.py']=digest
        target=torch.nn.Embedding(2,5376,dtype=torch.bfloat16);draft=torch.nn.Embedding(2,1024,dtype=torch.bfloat16)
        model=NS(model=NS(embed_tokens=draft));share(None,model,NS(model=NS(embed_tokens=target)))
        # A single projection column exercises the exact input-dimension rule
        # without allocating the real1024-wide projection or decoder weights.
        projection=torch.zeros((2*5376,1),dtype=torch.bfloat16)
        witness=NS(embed_tokens=model.model.embed_tokens,normalizer=torch.tensor(5376**.5),layers=[],norm=torch.nn.Identity(),
            pre_projection=lambda x:(x@projection,None),post_projection=lambda x:(x.expand(-1,5376),None))
        witness.embed_input_ids=embed.__get__(witness)
        row=dict(target_PP=pp,embedding_shared=model.model.embed_tokens is target,
                 resulting_input_width=model.model.embed_tokens.embedding_dim+5376,required_input_width=2*5376)
        try:
            output=forward(witness,torch.tensor([0]),torch.tensor([0]),torch.zeros((1,5376),dtype=torch.bfloat16))
            row.update(shape_passed=True,output_shapes=[list(v.shape) for v in output])
        except RuntimeError as error:
            row.update(shape_passed=False,error=str(error))
        rows.append(row)
    assert rows[0]['shape_passed'] and rows[0]['embedding_shared']
    assert not rows[1]['shape_passed'] and not rows[1]['embedding_shared'] and rows[1]['resulting_input_width']==6400
    print(json.dumps(dict(passed=True,GPU_devices=0,model_startups=0,actual_decoder_layers=0,downloaded_weight_bytes=0,
        public_metadata_source='https://huggingface.co/google/gemma-4-31B-it-assistant/raw/main/config.json',
        supplied_public_config=dict(draft_hidden_size=1024,target_backbone_hidden_size=5376),cases=rows,installed_source_sha256=sources,
        scope='Exact installed method bodies plus real CPU BF16 embedding/concat/matmul, decoder layers omitted. '
              'Conditional witness for input_embeds=None and these public non-QAT widths; not full model initialization, QAT pairing or all PP runtime paths. '
              'PP6 skips the shared target embedding in this native branch and reaches6400 vs10752 projection dimensions. '
              'Before any GPU MTP experiment verify matching QAT metadata, embedding supply, target KV donors and actual V2 lifecycle. '
              'No serving source, target arithmetic, quality tolerance or current sweep is changed.')))


if __name__=='__main__':run()
