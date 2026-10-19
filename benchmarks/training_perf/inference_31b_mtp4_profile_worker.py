"""NVTX-only attribution of native target logits and the MTP proposal path."""
from functools import wraps
import json
import os
from pathlib import Path

import torch
from vllm.model_executor.models.gemma4 import Gemma4ForCausalLM
from vllm.model_executor.models.gemma4_mtp import Gemma4MTP
from vllm.v1.worker.gpu.spec_decode.gemma4.speculator import Gemma4Speculator
from inference_31b_mtp4_lanes12 import TwelveLaneWitness

SHAPES = set()
TARGET_LOGITS = Gemma4ForCausalLM.compute_logits
DRAFT_LOGITS = Gemma4MTP.compute_logits
PROPOSE = Gemma4Speculator.propose


def logits_range(native, kind):
    @wraps(native)
    def traced(self, hidden_states, *args, **kwargs):
        if torch.compiler.is_compiling():
            return native(self, hidden_states, *args, **kwargs)
        shape = tuple(hidden_states.shape)
        label = f'gemma31b_{kind}_logits_M{shape[0]}_K{shape[-1]}'
        if (kind, shape) not in SHAPES:
            SHAPES.add((kind, shape))
            weight = getattr(getattr(self, 'lm_head', None), 'weight', None)
            row = dict(pid=os.getpid(), kind=kind, shape=shape, dtype=str(hidden_states.dtype),
                model_class=type(self).__name__, masked_embedding=getattr(self, 'masked_embedding', None) is not None,
                lm_head_weight_shape=list(weight.shape) if weight is not None else None)
            with Path(f'/kaggle/working/cuda_trace/head_shapes_{os.getpid()}.jsonl').open('a') as stream:
                stream.write(json.dumps(row)+'\n')
        torch.cuda.nvtx.range_push(label)
        try:
            return native(self, hidden_states, *args, **kwargs)
        finally:
            torch.cuda.nvtx.range_pop()
    return traced


@wraps(PROPOSE)
def traced_propose(self, *args, **kwargs):
    torch.cuda.nvtx.range_push('gemma31b_assistant_propose')
    try:
        return PROPOSE(self, *args, **kwargs)
    finally:
        torch.cuda.nvtx.range_pop()


Gemma4ForCausalLM.compute_logits = logits_range(TARGET_LOGITS, 'target')
Gemma4MTP.compute_logits = logits_range(DRAFT_LOGITS, 'assistant')
Gemma4Speculator.propose = traced_propose


class MTP4ProfileWitness(TwelveLaneWitness):
    def gemma31b_profile_witness(self):
        return dict(rank=self.rank, pid=os.getpid(), shapes=[dict(kind=k, shape=s) for k, s in sorted(SHAPES)],
            target_logits_delegates=Gemma4ForCausalLM.compute_logits.__wrapped__ is TARGET_LOGITS,
            assistant_logits_delegates=Gemma4MTP.compute_logits.__wrapped__ is DRAFT_LOGITS,
            propose_delegates=Gemma4Speculator.propose.__wrapped__ is PROPOSE,
            tensor_outputs_copied_or_modified=False)
