"""Compose native MTP/M32 with the operation-qualified5090 five-query guard."""
import hashlib
import json
import os
from pathlib import Path

import inference_adk_qat_prefill_worker as prefill
import inference_adk_qat_query3_policy as policy
import inference_adk_qat_query3_tile as query3
import inference_adk_qat_query3_actual_capture as actual_capture

import inference_adk_qat_query5_tile as query5
from inference_adk_qat_mtp_prefill_worker import MtpPrefillWorkerExtension

HELPER_SHA = '78c21971bb934556a536e881c32dce341f852acb7cd6fdc07f1d5a8735414c4b'
SELECTION_SHA = 'a8a703056fb7d1fa82952fbd1dd6969a726b9760aac087ca79fd4e2925d26191'
if hashlib.sha256(Path(query5.__file__).read_bytes()).hexdigest() != HELPER_SHA:
    raise ValueError('Require the exact range-qualified five-query helper')

QUERY3_HELPER_SHA = '6cacfe2812cee531ea14d49954e17309dce281a960a48b6c8b7a32dc1551c802'
QUERY3_SELECTION_SHA = 'bbeab6c85da151fd78340a7c82c0531fc1cc2742ba7603872c36020b4c9ba123'
if hashlib.sha256(Path(query3.__file__).read_bytes()).hexdigest() != QUERY3_HELPER_SHA:
    raise ValueError('Require the independently closed three-query helper')

_FORWARD = policy.wrap(prefill._NATIVE, prefill.helper.build(prefill._NATIVE), query5.build(prefill._NATIVE), actual_capture.wrap(query3.build(prefill._NATIVE),prefill._NATIVE))
prefill._FORWARD = _FORWARD
prefill.triton_attn.unified_attention = _FORWARD
print(json.dumps(dict(type='native_query5_reuse_policy', pid=os.getpid(), default_enabled=True,
    eligible_capability=[12, 0], qualified_context_counts=policy.QUALIFIED_CONTEXT_COUNTS,
    max_query_length=5, global_head_size=512, query_heads=8, KV_heads=1, block_size=16,
    query_tile=32, num_warps=4, helper_sha256=HELPER_SHA, selection_sha256=SELECTION_SHA,
    policy_source_sha256=hashlib.sha256(Path(policy.__file__).read_bytes()).hexdigest(),
    source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())), flush=True)



print(json.dumps(dict(type='native_query3_reuse_policy', pid=os.getpid(), default_enabled=True,
    qualified_context_counts={str(cap):list(counts) for cap,counts in policy.QUALIFIED_QUERY3_COUNTS.items()},
    max_query_length=3, global_head_size=512, query_heads=8, KV_heads=1, block_size=16,
    query_tile=32, num_warps=4, helper_sha256=QUERY3_HELPER_SHA,
    selection_sha256=QUERY3_SELECTION_SHA,
    policy_source_sha256=hashlib.sha256(Path(policy.__file__).read_bytes()).hexdigest(),
    source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())), flush=True)

class MtpQuery3ActualWorkerExtension(MtpPrefillWorkerExtension):
    def query5_attention_policy(self):
        import torch
        prop = torch.cuda.get_device_properties(self.device)
        eligible = (prop.major, prop.minor) == (12, 0)
        return dict(installed=prefill.triton_attn.unified_attention is _FORWARD and prefill._FORWARD is _FORWARD,
            enabled=_FORWARD.query5_enabled, prefill_enabled=_FORWARD.enabled,
            eligible_architecture=eligible,
            effective_enabled=_FORWARD.enabled and _FORWARD.query5_enabled and eligible,
            selected_calls=_FORWARD.query5_selected_calls,
            selected_context_counts=dict(_FORWARD.query5_shape_calls),
            qualified_context_counts=list(policy.QUALIFIED_CONTEXT_COUNTS),
            helper_sha256=HELPER_SHA, selection_sha256=SELECTION_SHA,
            policy_source_sha256=hashlib.sha256(Path(policy.__file__).read_bytes()).hexdigest(),
            worker_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            actual_UUID=str(prop.uuid), capability=[prop.major, prop.minor])

    def set_prefill_attention_policy(self, enabled):
        result = super().set_prefill_attention_policy(enabled)
        _FORWARD.query5_selected_calls = 0
        _FORWARD.query5_shape_calls.clear()
        _FORWARD.query3_selected_calls = 0
        _FORWARD.query3_shape_calls.clear()
        return result

    def set_query5_attention_policy(self, enabled):
        if type(enabled) is not bool:
            raise ValueError('Require an explicit Boolean witness mode')
        _FORWARD.query5_enabled = enabled
        _FORWARD.query5_selected_calls = 0
        _FORWARD.query5_shape_calls.clear()
        _FORWARD.query3_selected_calls = 0
        _FORWARD.query3_shape_calls.clear()
        _FORWARD.selected_calls = 0
        return self.query5_attention_policy()


    def query3_attention_policy(self):
        import torch
        prop = torch.cuda.get_device_properties(self.device)
        counts = policy.QUALIFIED_QUERY3_COUNTS.get((prop.major, prop.minor), ())
        return dict(installed=prefill.triton_attn.unified_attention is _FORWARD and prefill._FORWARD is _FORWARD,
            enabled=_FORWARD.query3_enabled, prefill_enabled=_FORWARD.enabled,
            effective_enabled=_FORWARD.enabled and _FORWARD.query3_enabled and bool(counts),
            selected_calls=_FORWARD.query3_selected_calls,
            selected_context_counts=dict(_FORWARD.query3_shape_calls),
            qualified_context_counts=list(counts), helper_sha256=QUERY3_HELPER_SHA,
            selection_sha256=QUERY3_SELECTION_SHA,
            policy_source_sha256=hashlib.sha256(Path(policy.__file__).read_bytes()).hexdigest(),
            worker_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            actual_UUID=str(prop.uuid), capability=[prop.major, prop.minor])

    def set_query3_attention_policy(self, enabled):
        if type(enabled) is not bool:
            raise ValueError('Require an explicit Boolean witness mode')
        _FORWARD.query3_enabled = enabled
        _FORWARD.query3_selected_calls = 0
        _FORWARD.query3_shape_calls.clear()
        _FORWARD.selected_calls = 0
        return self.query3_attention_policy()
