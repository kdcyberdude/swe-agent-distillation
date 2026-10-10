"""Restrictive same-stream correction of frozen synchronous owner V1.

No runtime layer protocol is bound; no event/pipeline or performance claim.
Only the stream that issued this layer's gather may consume its raw views.
"""
import importlib.util
from pathlib import Path

V1 = Path(__file__).resolve().with_name("sft31-current-P2P-layer-sharded-owner-resume-20261010-candidate-v1.py")
spec = importlib.util.spec_from_file_location("frozen_synchronous_byte_owner_V1", V1)
baseline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(baseline)
layer_layout, spans, load_local_shard = baseline.layer_layout, baseline.spans, baseline.load_local_shard
WORLD, RAW_BYTES, LAYER_BYTES, LOCAL_BYTES = baseline.WORLD, baseline.RAW_BYTES, baseline.LAYER_BYTES, baseline.LOCAL_BYTES


def owner_class(original):
    class SameStreamLayerShardedOwner(baseline.owner_class(original)):
        def __init__(self, torch, native, decode_weight, device, dist, *, group=None,
                     root_admitted=False, lifecycle_bound=False, shard_loader=load_local_shard):
            super().__init__(torch, native, decode_weight, device, dist, group=group,
                             root_admitted=root_admitted, lifecycle_bound=lifecycle_bound,
                             shard_loader=shard_loader)
            self.gather_stream = None

        def mark_stream(self):
            stream = self.torch.cuda.current_stream(self.device)
            baseline.require(self.layer_buffer is None or stream == self.gather_stream,
                             "Gathered raw views require the SAME issuing/consumer CUDA stream")
            super().mark_stream()

        def enter_layer(self, layer):
            stream = self.torch.cuda.current_stream(self.device)
            if self.layer_buffer is not None and self.current_layer == layer:
                # V1's repeated entry returns before mark_stream; guard it too.
                baseline.require(stream == self.gather_stream,
                                 "Retained gathered layer requires the SAME issuing/consumer CUDA stream")
            else:
                # V1 synchronizes all old consumers before its new gather; that
                # next gather is issued from this exact current stream.
                self.gather_stream = stream
            return super().enter_layer(layer)

        def close(self):
            super().close()
            self.gather_stream = None

    return SameStreamLayerShardedOwner
