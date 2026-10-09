"""Read-only realized E2B head RPC plus the prepared chat512 sampler witness.

No CUDA work at import. A parent must independently pin this extension and the
installed sources; requested HF overrides are not a realized-runtime proof.
"""
import hashlib
import inspect
import os
from pathlib import Path

from e2b_chat_sampler_witness_v1 import DensityWitness
from e2b_public_episode_v1 import require

ROOT = Path(__file__).resolve().parents[3]


def check_realized(fields):
    require(fields['realized_head_dtype'] == 'torch.float32'
            and fields['realized_soft_cap'] == 30.0 and fields['realized_scale'] == 1.0
            and fields['realized_logits_as_input'] is False
            and all(fields[key] == 'float32' for key in (
                'top_hf_head_dtype', 'text_hf_head_dtype', 'language_hf_head_dtype'))
            and fields['head_weight_dtype'] == 'torch.bfloat16'
            and fields['head_weight_shape'] == [262144, 1536]
            and fields['classic_runner'] and fields['enforce_eager']
            and not fields['async_scheduling'] and fields['max_model_len'] == 32768,
            'Realized E2B FP32 head/default BF16 synchronous eager contract differs')
    return fields


class CycleWitness(DensityWitness):
    def e2b_cycle_runtime_witness_v1(self):
        model_config = self.vllm_config.model_config
        require(Path(model_config.model).resolve() == ROOT/'models/gemma-4-E2B-it'
                and self.vllm_config.parallel_config.tensor_parallel_size == 1,
                'Pinned E2B TP1 base required')
        language = self.model_runner.model.language_model
        processor = language.logits_processor
        source = Path(inspect.getfile(type(processor))).resolve()
        fields = {'kind': 'e2b_cycle_runtime_witness_v1', 'worker_pid': os.getpid(),
            'CUDA_VISIBLE_DEVICES': os.environ.get('CUDA_VISIBLE_DEVICES'),
            'base_model_path': str(Path(model_config.model).resolve()),
            'realized_head_dtype': str(processor.head_dtype), 'realized_soft_cap': processor.soft_cap,
            'realized_scale': processor.scale, 'realized_logits_as_input': processor.logits_as_input,
            'top_hf_head_dtype': getattr(model_config.hf_config, 'head_dtype', None),
            'text_hf_head_dtype': getattr(model_config.hf_config.text_config, 'head_dtype', None),
            'language_hf_head_dtype': getattr(language.config, 'head_dtype', None),
            'head_weight_dtype': str(language.lm_head.weight.dtype),
            'head_weight_shape': list(language.lm_head.weight.shape),
            'classic_runner': not self.vllm_config.use_v2_model_runner,
            'enforce_eager': model_config.enforce_eager,
            'async_scheduling': self.model_runner.use_async_scheduling,
            'max_model_len': model_config.max_model_len,
            'processor_source': str(source), 'processor_source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
            'observer_source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'scope': 'Read-only actual text submodel processor/config fields; resident adapter and sampled distribution require separate witnesses'}
        return check_realized(fields)
