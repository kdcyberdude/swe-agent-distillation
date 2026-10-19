"""Keep native target sampling/feedback; skip discarded Q-only MTP proposals."""
import hashlib
import inspect
import torch
from pathlib import Path

from vllm.v1.worker.gpu.spec_decode.gemma4.speculator import Gemma4Speculator
from inference_31b_value_columns_worker import ColumnCPUFeedbackWitness
import inference_31b_mtp_worker as observer
from inference_31b_partial_prefill_drafts import PartialPrefillDrafts,wrapped

NATIVE=Gemma4Speculator.propose
NATIVE_SOURCE_SHA256='5b97f54e20ddf65b98e939832d050745f67ef43cfa145786da300f1a8322e3c6'
GEMMA_SOURCE_SHA256='9991210d7babd2caf2cd10797ca8688543dedeafbc3b86bc7c979c1a6ae9f949'
assert NATIVE is observer.propose
assert hashlib.sha256(Path(inspect.getfile(inspect.unwrap(observer._PROPOSE))).read_bytes()).hexdigest()==NATIVE_SOURCE_SHA256
assert hashlib.sha256(Path(inspect.getfile(Gemma4Speculator)).read_bytes()).hexdigest()==GEMMA_SOURCE_SHA256
POLICY=PartialPrefillDrafts(NATIVE)
Gemma4Speculator.propose=torch.inference_mode()(wrapped(POLICY))


class PartialPrefillCPUFeedbackWitness(ColumnCPUFeedbackWitness):
    def gemma31b_partial_prefill_witness(self):
        return dict(rank=self.rank,native_propose_source_sha256=NATIVE_SOURCE_SHA256,
            gemma_speculator_source_sha256=GEMMA_SOURCE_SHA256,
            fallback_delegates=Gemma4Speculator.propose.__wrapped__.__wrapped__ is NATIVE,
            installed_for_entire_engine=True,skipped_calls=POLICY.skipped_calls,
            skipped_prompt_tokens=POLICY.skipped_prompt_tokens,delegated_calls=POLICY.delegated_calls,
            discarded_chunks=POLICY.discarded_chunks,
            scope='Only unfinished singleton<=1K prefill chunks; final chunks/decode/dummy/DP/PCP/MM delegate. Native target sample,postprocess,KV,verifier and all3feedback messages stay unchanged.')
