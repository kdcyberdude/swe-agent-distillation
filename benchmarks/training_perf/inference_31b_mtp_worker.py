"""Private PP6 native embedding-sharing hook and read-only MTP witnesses."""
import hashlib
import inspect

import torch
from vllm.distributed.parallel_state import get_pp_group,get_tensor_model_parallel_world_size
from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding
from vllm.v1.worker.gpu.spec_decode.gemma4.speculator import Gemma4Speculator
from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler

from inference_31b_cast_policy_witness import CastPolicyWitness
from inference_31b_mtp_embedding import share_native_embedding

SOURCE_SHA='9991210d7babd2caf2cd10797ca8688543dedeafbc3b86bc7c979c1a6ae9f949'
VERIFIER_SHA='030db5bfca162cc1f305112f299de5d6d61c59d3ed0807fee46575441ca4086d'
with open(inspect.getfile(Gemma4Speculator),'rb') as stream:
    if hashlib.file_digest(stream,'sha256').hexdigest()!=SOURCE_SHA:raise ValueError('Native31B MTP source changed')
with open(inspect.getfile(RejectionSampler),'rb') as stream:
    if hashlib.file_digest(stream,'sha256').hexdigest()!=VERIFIER_SHA:raise ValueError('Native standard verifier source changed')
_PROPOSE=Gemma4Speculator.propose
_VERIFY=RejectionSampler.__call__
_CALLS=dict(propose=0,verify=0)


def share(self,draft_model,target_model):
    parallel=self.vllm_config.parallel_config;group=get_pp_group()
    if ((parallel.tensor_parallel_size,parallel.pipeline_parallel_size,parallel.data_parallel_size)!=(1,6,1) or
            group.world_size!=6 or not group.is_last_rank or get_tensor_model_parallel_world_size()!=1 or
            self.vllm_config.model_config.quantization!='compressed-tensors' or
            self.vllm_config.model_config.dtype!=torch.bfloat16):
        raise ValueError('Private embedding hook requires actual last-rank native TP1PP6DP1 QAT/BF16')
    target=target_model.get_language_model() if hasattr(target_model,'get_language_model') else target_model
    embedding=target.model.embed_tokens
    if not isinstance(embedding,VocabParallelEmbedding) or embedding.weight.device!=torch.device('cuda',torch.cuda.current_device()):
        raise ValueError('Last PP stage has no resident native target embedding; do not substitute another tensor')
    self._gemma31b_embedding=share_native_embedding(draft_model,target)


def propose(self,*args,**kwargs):
    result=_PROPOSE(self,*args,**kwargs);_CALLS['propose']+=1;return result


def verify(self,*args,**kwargs):
    result=_VERIFY(self,*args,**kwargs);_CALLS['verify']+=1;return result


Gemma4Speculator._share_embeddings=share
Gemma4Speculator.propose=propose
RejectionSampler.__call__=verify


class MtpWorkerExtension(CastPolicyWitness):
    def gemma31b_mtp_witness(self,reset=False):
        runner=self.model_runner;config=self.vllm_config;speculator=runner.speculator
        result=dict(rank=self.rank,runner_module=type(runner).__module__,last_PP=get_pp_group().is_last_rank,
            speculator=type(speculator).__name__ if speculator is not None else None,
            observer_calls=dict(_CALLS),native_speculator_sha256=SOURCE_SHA,
            native_verifier_sha256=VERIFIER_SHA,standard_verifier_body_unmodified=True,
            embedding_hook_installed=Gemma4Speculator._share_embeddings is share)
        if speculator is not None:
            draft=config.speculative_config.draft_model_config
            result.update(embedding=getattr(speculator,'_gemma31b_embedding',None),
                method=config.speculative_config.method,drafts=config.speculative_config.num_speculative_tokens,
                rejection_method=config.speculative_config.rejection_sample_method,
                target_quantization=config.model_config.quantization,target_dtype=str(config.model_config.dtype),
                draft_quantization=draft.quantization,draft_dtype=str(draft.dtype),
                kv_sharing_targets=[layer.self_attn.attn.kv_sharing_target_layer_name for layer in speculator.model.model.layers])
        if reset:_CALLS.update(propose=0,verify=0)
        return result
