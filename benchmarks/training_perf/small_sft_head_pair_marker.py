"""One reusable current-stream marker after each unchanged peer request."""
from small_sft_head_pair_batched import HeadPair as Original


class HeadPair(Original):
    def __init__(self, torch, dist, group, rank, own, partial):
        super().__init__(torch, dist, group, rank, own, partial)
        self.marker = torch.cuda.Event(enable_timing=True)
        self.marker.record()

    def send(self, tensor):
        work = super().send(tensor)
        self.marker.record()
        return work

    def receive(self, tensor):
        work = super().receive(tensor)
        self.marker.record()
        return work
