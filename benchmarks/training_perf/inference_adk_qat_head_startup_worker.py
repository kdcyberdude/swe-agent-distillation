"""Install the startup-only head observer before native model construction."""
import json
from vllm.config import get_current_vllm_config
from vllm.model_executor.layers import logits_processor as native
from inference_adk_qat_head_startup import install

install(native.LogitsProcessor, native.__file__, get_current_vllm_config,
        lambda row: print(json.dumps(row), flush=True))

from inference_adk_qat_mtp_query5_worker import MtpQuery5WorkerExtension


class HeadStartupWorkerExtension(MtpQuery5WorkerExtension):
    pass
