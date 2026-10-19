"""CPU-only PP6 input lookup candidate; no decoder or serving patch."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace as NS

import torch
from probe_MTP_PP_embedding_shape import method


class HeadLookup(torch.nn.Module):
    def __init__(self, weight):
        super().__init__()
        self.weight = weight

    def forward(self, input_ids):
        return torch.nn.functional.embedding(input_ids, self.weight)


def run(config_path):
    config=json.loads(config_path.read_text());h=config['backbone_hidden_size'];d=config['text_config']['hidden_size']
    assert (h,d)==(5376,1024) and config['use_ordered_embeddings'] is False
    torch.set_num_threads(1);torch.manual_seed(42)
    namespace=dict(torch=torch,get_pp_group=lambda:NS(world_size=6))
    share,source1=method('v1/worker/gpu/spec_decode/gemma4/speculator.py','Gemma4Speculator','_share_embeddings',namespace)
    embed,source2=method('model_executor/models/gemma4_mtp.py','Gemma4MultiTokenPredictor','embed_input_ids',namespace)
    forward,_=method('model_executor/models/gemma4_mtp.py','Gemma4MultiTokenPredictor','forward',namespace)
    target_embedding=torch.nn.Embedding(128,h,dtype=torch.bfloat16)
    target_head=torch.nn.Linear(h,128,bias=False,dtype=torch.bfloat16)
    target_head.weight=target_embedding.weight
    draft_embedding=torch.nn.Embedding(128,d,dtype=torch.bfloat16)
    draft_head=torch.nn.Linear(d,128,bias=False,dtype=torch.bfloat16);draft_head.weight=draft_embedding.weight
    draft_weight=draft_head.weight;draft=NS(model=NS(embed_tokens=draft_embedding))
    share(None,draft,NS(model=NS(embed_tokens=target_embedding)))
    assert draft.model.embed_tokens is draft_embedding
    ids=torch.arange(128);positions=torch.arange(128);hidden=torch.randn(128,h,dtype=torch.bfloat16)
    projection=torch.randn(2*h,1,dtype=torch.bfloat16)
    def predictor(embedding):
        obj=NS(embed_tokens=embedding,normalizer=torch.tensor(h**.5),layers=[],norm=torch.nn.Identity(),
            pre_projection=lambda x:(x@projection,None),post_projection=lambda x:(x.expand(-1,h),None))
        obj.embed_input_ids=embed.__get__(obj)
        return obj
    original_failed=False
    try:forward(predictor(draft.model.embed_tokens),ids,positions,hidden)
    except RuntimeError as error:
        original_failed=True;original_error=str(error)
    assert original_failed
    lookup=HeadLookup(target_head.weight)
    assert lookup.weight is target_head.weight and lookup.weight.data_ptr()==target_head.weight.data_ptr()
    # PP1's shared-embedding branch supplies the reference input values.
    reference=predictor(target_embedding);candidate=predictor(lookup)
    assert torch.equal(reference.embed_input_ids(ids),candidate.embed_input_ids(ids))
    expected=forward(reference,ids,positions,hidden);actual=forward(candidate,ids,positions,hidden)
    assert all(torch.equal(a,b) and a.dtype==b.dtype for a,b in zip(expected,actual,strict=True))
    assert draft_head.weight is draft_weight and tuple(draft_head.weight.shape)==(128,d)
    print(json.dumps(dict(passed=True,GPU_devices=0,model_startups=0,downloaded_weight_bytes=0,
        config_sha256=hashlib.sha256(config_path.read_bytes()).hexdigest(),
        installed_source_sha256={'v1/worker/gpu/spec_decode/gemma4/speculator.py':source1,
                                 'model_executor/models/gemma4_mtp.py':source2},
        source_dimensions=dict(target_backbone=h,draft_hidden=d),CPU_vocabulary_rows=128,actual_decoder_layers=0,
        native_PP6_without_shared_embedding_fails=True,original_error=original_error,
        candidate_lookup_aliases_existing_target_head=True,candidate_extra_embedding_weight_bytes=0,
        scaled_embeddings_and_stub_projection_outputs_identical_to_PP1=True,assistant_own_lm_head_preserved=True,
        scope='Actual QAT assistant config and exact installed native methods. Synthetic represented BF16 input/head '
              'tables are identical, as required by the separately retained real checkpoint identity audit. '
              'Prototype target-head lookup fixes this CPU text input shape without another embedding tensor and '
              'does not replace the draft1024-wide lm_head. Uses128 vocabulary rows, one projection column and no '
              'decoder layers. Does not prove a resident PP6 target head exposes the expected runtime layout, QAT '
              'assistant pairing, target KV donor wiring, multi-rank lifecycle, full model numerics or performance. '
              'No serving image/source, current quality sweep, generation policy or GPU job is changed.')))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--config',type=Path,required=True)
    run(parser.parse_args().config)
