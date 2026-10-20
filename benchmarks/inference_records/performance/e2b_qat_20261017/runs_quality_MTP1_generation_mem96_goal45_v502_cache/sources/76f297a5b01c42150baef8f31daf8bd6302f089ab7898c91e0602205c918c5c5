"""Opt-in native MTP2/4 V2 ledgers with the original committed-position arithmetic."""
import hashlib
import json
import os
from pathlib import Path

from inference_adk_qat_mmap_scheduler import MmapJSONL
import inference_adk_qat_spec_scheduler as committed


def validate_config(config, *, draft_tokens=2):
    parallel, spec = config.parallel_config, config.speculative_config
    if (draft_tokens not in (2, 4) or spec is None or spec.method != 'mtp' or spec.num_speculative_tokens != draft_tokens
            or spec.rejection_sample_method != 'standard'
            or spec.draft_model_config.quantization is not None
            or str(spec.draft_model_config.dtype) != 'torch.bfloat16'
            or not config.scheduler_config.async_scheduling or not config.use_v2_model_runner
            or config.cache_config.kv_sharing_fast_prefill or config.kv_transfer_config is not None
            or config.ec_transfer_config is not None
            or (parallel.tensor_parallel_size, parallel.pipeline_parallel_size) != (1, 1)
            or config.model_config.max_model_len != 32768
            or config.model_config.quantization != 'compressed-tensors'
            or str(config.model_config.dtype) != 'torch.bfloat16'):
        raise ValueError(f'MTP ledger requires native32K/QAT/BF16/TP1/PP1/async/V2/MTP{draft_tokens}/standard verification')


class MtpObservedScheduler(committed.SpecObservedScheduler):
    DRAFT_TOKENS = 2

    def __init__(self, vllm_config, *args, **kwargs):
        config = vllm_config
        committed.validate_native()
        validate_config(config, draft_tokens=self.DRAFT_TOKENS)
        raw = (Path(config.model_config.model)/'config.json').read_bytes()
        if hashlib.sha256(raw).hexdigest() != committed.CONFIG_SHA:
            raise ValueError('Original Gemma4 QAT config changed')
        # The original V1/ngram constructor remains strict. Initialize the same
        # native parent and reuse both of its observer hooks without alteration.
        committed.AsyncScheduler.__init__(self, config, *args, **kwargs)
        self._spec_ledger = committed.coefficients(json.loads(raw))
        attention = {}
        for row in self._spec_ledger['attention']:
            attention[row['window']] = attention.get(row['window'], 0)+row['flops_per_pair']
        self._spec_attention = list(attention.items())
        self._spec_pending = {}
        self._spec_cursors = {}
        committed.WORK.mkdir(parents=True, exist_ok=True)
        path = committed.WORK/f'rank{config.parallel_config.data_parallel_index}-{os.getpid()}.jsonl'
        with path.open('w') as stream:
            stream.write(json.dumps(dict(type='metadata', rank=config.parallel_config.data_parallel_index,
                ledger=self._spec_ledger, async_scheduling=True, speculation=f'mtp{self.DRAFT_TOKENS}',
                checkpoint_config_sha256=committed.CONFIG_SHA, native_sources=committed.NATIVE_HASHES,
                source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                committed_position_source_sha256=hashlib.sha256(Path(committed.__file__).read_bytes()).hexdigest()))+'\n')
        self._spec_log = MmapJSONL(path)


class Mtp4ObservedScheduler(MtpObservedScheduler):
    DRAFT_TOKENS = 4
