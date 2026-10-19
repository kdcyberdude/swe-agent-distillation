"""Native local2D policy plus bounded graph-dispatch evidence for a model witness."""
import hashlib
from pathlib import Path

from inference_adk_qat_graph_dispatch import observe
from inference_adk_qat_local2d import Local2DWorkerExtension
from vllm.v1.worker.gpu.cudagraph_utils import CudaGraphManager
import vllm.v1.worker.gpu.cudagraph_utils as dispatcher

DISPATCH_SHA = '6e9c042890603535e300a40df8ee159dbed1058a64a83ae50ff0329e332e05ff'
if hashlib.sha256(Path(dispatcher.__file__).read_bytes()).hexdigest() != DISPATCH_SHA:
    raise ValueError('Graph witness requires the pinned native dispatcher')
_REPORT = observe(CudaGraphManager)


class GraphDispatchWorkerExtension(Local2DWorkerExtension):
    def graph_dispatch_policy(self, reset=False):
        return dict(dispatcher_sha256=DISPATCH_SHA, **_REPORT(reset))
