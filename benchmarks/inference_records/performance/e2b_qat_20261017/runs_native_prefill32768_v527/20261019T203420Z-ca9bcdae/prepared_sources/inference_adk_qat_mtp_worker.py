"""Observe native Gemma4 MTP proposal/verification and shared target state."""
from functools import wraps
import hashlib
import inspect

from inference_adk_qat_local2d import Local2DWorkerExtension
from vllm.v1.worker.gpu.spec_decode.gemma4.speculator import Gemma4Speculator
from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler

SOURCES = {
    Gemma4Speculator: '9991210d7babd2caf2cd10797ca8688543dedeafbc3b86bc7c979c1a6ae9f949',
    RejectionSampler: '030db5bfca162cc1f305112f299de5d6d61c59d3ed0807fee46575441ca4086d',
}
for cls, digest in SOURCES.items():
    with open(inspect.getfile(cls), 'rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != digest:
            raise ValueError('MTP witness requires the pinned unchanged native proposer and sampler')
_NATIVE_PROPOSE = Gemma4Speculator.propose
_NATIVE_VERIFY = RejectionSampler.__call__
_CALLS = dict(propose=0, verify=0)


@wraps(_NATIVE_PROPOSE)
def propose(self, *args, **kwargs):
    result = _NATIVE_PROPOSE(self, *args, **kwargs)
    _CALLS['propose'] += 1
    return result


@wraps(_NATIVE_VERIFY)
def verify(self, *args, **kwargs):
    result = _NATIVE_VERIFY(self, *args, **kwargs)
    _CALLS['verify'] += 1
    return result


Gemma4Speculator.propose = propose
RejectionSampler.__call__ = verify


class MtpWorkerExtension(Local2DWorkerExtension):
    def mtp_runtime(self, reset=False):
        runner = self.model_runner
        config = runner.vllm_config
        speculator = runner.speculator
        target = runner.model.get_language_model() if hasattr(runner.model, 'get_language_model') else runner.model
        result = dict(runner_module=type(runner).__module__, speculator=type(speculator).__name__,
            method=config.speculative_config.method, drafts=config.speculative_config.num_speculative_tokens,
            rejection_method=config.speculative_config.rejection_sample_method,
            target_quantization=config.model_config.quantization, target_dtype=str(config.model_config.dtype),
            draft_quantization=config.speculative_config.draft_model_config.quantization,
            draft_dtype=str(config.speculative_config.draft_model_config.dtype),
            shared_embeddings=speculator.model.model.embed_tokens is target.model.embed_tokens,
            kv_sharing_targets=[layer.self_attn.attn.kv_sharing_target_layer_name
                for layer in speculator.model.model.layers],
            observer_installed=Gemma4Speculator.propose is propose and RejectionSampler.__call__ is verify,
            successful_native_calls=dict(_CALLS), native_source_sha256={cls.__name__: value for cls, value in SOURCES.items()})
        if reset:
            _CALLS.update(propose=0, verify=0)
        return result
