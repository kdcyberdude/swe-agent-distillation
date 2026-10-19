"""Install the operation-qualified split2 branch before model graph capture."""
import hashlib
from pathlib import Path

import inference_adk_qat_mtp_query5_worker as previous
import inference_adk_qat_prefill_worker as prefill
import inference_adk_qat_query5_segments as split2
from inference_adk_qat_mtp_phase_worker import MtpPhaseWorkerExtension
from inference_adk_qat_query5_small_policy import wrap

_BASE = previous._FORWARD
assert prefill._FORWARD is _BASE and prefill.triton_attn.unified_attention is _BASE
_FORWARD = wrap(_BASE, split2.build(prefill._NATIVE))
prefill.triton_attn.unified_attention = _FORWARD


def installed():
    return (prefill.triton_attn.unified_attention is _FORWARD and prefill._FORWARD is _BASE
            and previous._FORWARD is _BASE and _FORWARD.native_fallback is _BASE)


class MtpSmallBatchWorkerExtension(MtpPhaseWorkerExtension):
    def query5_attention_policy(self):
        result = super().query5_attention_policy()
        result['installed'] = installed()
        result['small_batch_split2'] = dict(installed=installed(), contexts=[24],
            capability=[12, 0], selected_python_calls=_FORWARD.split2_selected_calls,
            helper_sha256=hashlib.sha256(Path(split2.__file__).read_bytes()).hexdigest(),
            installed_before_model_capture=True,
            scope='Static diagnostic policy. Python counts include capture; they are not graph replay counts.')
        return result

    def local_attention_policy(self):
        result = super().local_attention_policy()
        result['installed'] = installed()
        return result

    def prefill_attention_policy(self):
        result = super().prefill_attention_policy()
        result['installed'] = installed()
        return result
