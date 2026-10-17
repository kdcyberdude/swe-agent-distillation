"""Release unused tied Gemma embeddings on intermediate pipeline stages only."""
import gc
import json
import os
from pathlib import Path

import torch
from vllm.distributed import get_pp_group
from vllm.model_executor.models.gemma4 import Gemma4ForCausalLM
from vllm.model_executor.models.utils import PPMissingLayer
from vllm.v1.worker.gpu_worker import Worker


def release_intermediate_embedding(language_model, rank, world_size):
    if world_size != 6 or not 0 <= rank < world_size:
        raise ValueError("Only the qualified six-stage layout is eligible")
    if rank in (0, world_size - 1):
        return 0
    model = language_model.model
    weight = model.embed_tokens.weight
    if (language_model.lm_head.weight is not weight or model.self_decoder.embed_tokens is not model.embed_tokens
            or model.embed_tokens_per_layer is not None or model.fast_prefill_enabled):
        raise ValueError("Expected tied embedding aliases without PLE/fast-prefill")
    released = weight.numel() * weight.element_size()
    # The normal PP forward consumes received hidden_states on intermediate
    # ranks. Its embedding entry point and logits head must never execute there.
    model.self_decoder.embed_tokens = PPMissingLayer()
    model.embed_tokens = PPMissingLayer()
    language_model.lm_head = PPMissingLayer()
    # Native weight_loader is bound to this module, creating a Parameter ->
    # module -> Parameter cycle. Drop the final local reference before collection.
    del weight
    gc.collect()
    return released


class GemmaPipelineMemoryWorker(Worker):
    def load_model(self, *, load_dummy_weights=False):
        config = self.model_config.hf_text_config
        if (self.parallel_config.tensor_parallel_size != 1 or self.parallel_config.pipeline_parallel_size != 6
                or self.lora_config is not None or config.hidden_size != 5376
                or config.num_hidden_layers != 60
                or getattr(config, "hidden_size_per_layer_input", 0)
                or self.cache_config.kv_sharing_fast_prefill):
            raise ValueError("Memory-only screen requires original 31B TP1/PP6 without adapters or PLE")
        super().load_model(load_dummy_weights=load_dummy_weights)
        # ModelConfig temporarily clears tie_word_embeddings when the checkpoint
        # has an lm_head. Native loading can re-tie identical represented tensors
        # without restoring that config flag; validate the actual aliases below.
        modules = [m for m in self.get_model().modules() if isinstance(m, Gemma4ForCausalLM)]
        if len(modules) != 1:
            raise ValueError("Expected exactly one native Gemma language model")
        rank = get_pp_group().rank_in_group
        before = torch.cuda.memory_allocated()
        parameters = {n: (p.data_ptr(), p.shape, p.dtype, None if torch.is_inference(p) else p._version)
                      for n, p in self.get_model().named_parameters()}
        released = release_intermediate_embedding(modules[0], rank, 6)
        after = torch.cuda.memory_allocated()
        path = Path(os.environ["GEMMA_PP_MEMORY_AUDIT"])
        path.mkdir(parents=True, exist_ok=True)
        audit = dict(rank=rank, expected_freed_bytes=released, freed_bytes=before - after,
                     allocated_before=before, allocated_after=after)
        write_path = path / f"rank{rank}.json"
        write_path.write_text(json.dumps(audit, indent=2) + "\n")
        if before - after != released:
            raise ValueError("Allocated release differs from expected embedding bytes; see memory audit")
        # vLLM's KV budget uses this measured model-weight allocation. Preserve
        # its original accounting and subtract only storage actually freed.
        self.model_runner.model_memory_usage -= released
        if self.model_runner.model_memory_usage <= 0:
            raise ValueError("Invalid model memory accounting")
        for name, parameter in self.get_model().named_parameters():
            if parameters[name] != (parameter.data_ptr(), parameter.shape, parameter.dtype,
                                    None if torch.is_inference(parameter) else parameter._version):
                raise ValueError("A retained parameter changed during memory release")
        write_path.write_text(json.dumps(dict(**audit,
            model_memory_usage=self.model_runner.model_memory_usage,
            retained_parameter_metadata_unchanged=True,
            scope="Only unreachable tied embedding aliases on intermediate PP ranks removed. "
                  "No executed kernel, represented weight, dtype or tensor-parallel reduction changed."), indent=2) + "\n")
