"""Capture both q5 variants before real prefixes; compare on one model/KV pool."""
from functools import wraps
import hashlib
import inspect
from pathlib import Path

import torch
from vllm.v1.worker.gpu.cudagraph_utils import ModelCudaGraphManager
import inference_adk_qat_mtp_query5_worker as previous
import inference_adk_qat_prefill_worker as prefill
import inference_adk_qat_query5_segments as split2
from inference_adk_qat_graph_variants import prepare, select
from inference_adk_qat_mtp_phase_worker import MtpPhaseWorkerExtension
from inference_adk_qat_query5_small_policy import wrap

GRAPH_SHA = '6e9c042890603535e300a40df8ee159dbed1058a64a83ae50ff0329e332e05ff'
assert hashlib.sha256(Path(inspect.getfile(ModelCudaGraphManager)).read_bytes()).hexdigest() == GRAPH_SHA
_BASE = previous._FORWARD
assert prefill.triton_attn.unified_attention is _BASE
_SPLIT2 = wrap(_BASE, split2.build(prefill._NATIVE))


def forward(**kwargs):
    return (_SPLIT2 if forward.enabled else _BASE)(**kwargs)


forward.enabled = False
prefill.triton_attn.unified_attention = forward
_NATIVE_CAPTURE = ModelCudaGraphManager.capture


@wraps(_NATIVE_CAPTURE)
def capture(manager, *args, **kwargs):
    result = _NATIVE_CAPTURE(manager, *args, **kwargs)
    before = torch.cuda.memory_reserved()
    if prepare(manager, lambda:_NATIVE_CAPTURE(manager, *args, **kwargs), forward):
        torch.cuda.synchronize()
        extra = max(0, torch.cuda.memory_reserved() - before)
        assert extra <= 512 * 2**20, 'Alternate q5 graph exceeds declared extra Torch reservation'
        manager.split2_extra_reserved_bytes = extra
    return result


ModelCudaGraphManager.capture = capture


def installed():
    return (prefill.triton_attn.unified_attention is forward and prefill._FORWARD is _BASE
            and previous._FORWARD is _BASE and ModelCudaGraphManager.capture is capture)


class MtpSharedGraphWorkerExtension(MtpPhaseWorkerExtension):
    def query5_attention_policy(self):
        result = super().query5_attention_policy()
        result['installed'] = installed()
        manager = self.model_runner.cudagraph_manager
        result['shared_graphs'] = dict(prepared=hasattr(manager, 'split2_q5_graphs'),
            candidate_active=forward.enabled, candidate_python_calls=_SPLIT2.split2_selected_calls,
            alternate_graphs=len(getattr(manager, 'split2_q5_graphs', {})),
            extra_Torch_reserved_bytes=getattr(manager, 'split2_extra_reserved_bytes', None))
        return result

    def local_attention_policy(self):
        result = super().local_attention_policy()
        result['installed'] = installed()
        return result

    def prefill_attention_policy(self):
        result = super().prefill_attention_policy()
        result['installed'] = installed()
        return result

    def begin_mtp_phase_profile(self):
        manager = self.model_runner.cudagraph_manager
        assert manager.split2_q5_graphs and not forward.enabled
        torch.cuda.synchronize()
        select(manager, forward, True)
        result = super().begin_mtp_phase_profile()
        observer = self._mtp_phase_observer

        def record(native):
            def call(desc, *args, **kwargs):
                if observer.active is not None and desc in manager.split2_q5_graphs:
                    observer.active['q5_candidate_graph_replayed'] = manager.graphs[desc] is manager.split2_q5_graphs[desc]
                return native(desc, *args, **kwargs)
            return call

        observer.patch(manager, 'run_fullgraph', record)
        result['shared_graphs'] = self.query5_attention_policy()['shared_graphs']
        return result

    def end_mtp_phase_profile(self):
        result = super().end_mtp_phase_profile()
        select(self.model_runner.cudagraph_manager, forward, False)
        result['native_graphs_restored'] = not forward.enabled
        return result
