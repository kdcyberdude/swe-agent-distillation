"""Observe native Gemma4 fast-prefill selection in an isolated MTP experiment."""
from functools import wraps
import hashlib
import inspect
from pathlib import Path

from vllm.config import vllm as config_module
from vllm.forward_context import get_forward_context
from vllm.model_executor.models.gemma4 import Gemma4Model
from vllm.v1.attention.backends.utils import KVSharingFastPrefillMetadata
from inference_adk_qat_mtp_prefill_worker import MtpPrefillWorkerExtension

MODEL_SHA = '16ac0a67dcf5dd695a59edb177f20e1e69d9c3ec45c5883744470c7c06c516a3'
CONFIG_SHA = '637593be949bb6e3ea93c0af8f4b46e5ea6cc1ea8284adeeee3bfec1d9b5bb47'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


if sha(inspect.getfile(Gemma4Model)) != MODEL_SHA or sha(config_module.__file__) != CONFIG_SHA:
    raise ValueError('Require the pinned model and private experimental config overlay')

_NATIVE = Gemma4Model.fast_prefill_forward
_COUNTS = dict(calls=0, reduced_calls=0, input_rows=0, selected_rows=0, padded_cross_rows=0)


@wraps(_NATIVE)
def observed(self, input_ids, positions, *args, **kwargs):
    context = get_forward_context()
    metadata = context.attn_metadata
    metadata = metadata.get(self.layers[-1].self_attn.attn.layer_name) if isinstance(metadata, dict) else None
    result = _NATIVE(self, input_ids, positions, *args, **kwargs)
    _COUNTS['calls'] += 1
    if isinstance(metadata, KVSharingFastPrefillMetadata) and metadata.num_logits_indices is not None:
        count = metadata.num_logits_indices
        _COUNTS['reduced_calls'] += int(count < positions.shape[0])
        _COUNTS['input_rows'] += positions.shape[0]
        _COUNTS['selected_rows'] += count
        _COUNTS['padded_cross_rows'] += metadata.logits_indices_padded.shape[0]
    return result


Gemma4Model.fast_prefill_forward = observed


class FastPrefillMtpWorkerExtension(MtpPrefillWorkerExtension):
    def fast_prefill_policy(self, reset=False):
        runner = self.model_runner
        target = runner.model.get_language_model() if hasattr(runner.model, 'get_language_model') else runner.model
        result = dict(installed=Gemma4Model.fast_prefill_forward is observed,
            enabled=runner.vllm_config.cache_config.kv_sharing_fast_prefill,
            model_enabled=target.model.fast_prefill_enabled,
            runner_helper_installed=runner.fast_prefill is not None,
            counts=dict(_COUNTS), model_source_sha256=MODEL_SHA, config_source_sha256=CONFIG_SHA,
            observer_source_sha256=sha(__file__),
            scope='Native successful target-forward row selections only; includes rejected/padded execution. No useful-FLOP credit.')
        if reset:
            _COUNTS.update({key: 0 for key in _COUNTS})
        return result
