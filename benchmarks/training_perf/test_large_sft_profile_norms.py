import torch
from types import SimpleNamespace

from benchmarks.training_perf import large_sft_profile_norms as capture
from benchmarks.training_perf.large_sft_profile_norms import sample_rows


def test_sampling_keeps_complete_real_rows_without_flattening_strided_storage():
    source = torch.arange(2 * 17 * 3 * 256).reshape(2, 17, 3, 256)[1:2].to(torch.bfloat16)
    incoming = source.transpose(1, 2)
    sampled = sample_rows(torch, incoming, count=7)
    wanted = incoming.reshape(-1, 256)[torch.linspace(0, 50, 7).long()]
    torch.testing.assert_close(sampled, wanted, rtol=0, atol=0)
    assert sampled.is_contiguous() and not sampled.requires_grad


def test_single_head_short_input_retains_all_rows():
    source = torch.randn(1, 13, 5376, dtype=torch.bfloat16)
    torch.testing.assert_close(sample_rows(torch, source), source[0], rtol=0, atol=0)


def test_norm_capture_unpacks_checkpoint_saved_tensors_once(tmp_path, monkeypatch):
    class RetiredChunks:
        @staticmethod
        def backward(ctx, incoming):
            inputs, = ctx.saved_tensors
            return inputs, None, None, None
    def forward(module, inputs):
        return RetiredChunks
    module = SimpleNamespace(_actor_eager_norm_stem='norm',
                             forward=forward.__get__(object()))
    monkeypatch.setattr(capture.profile.Profile, 'start', lambda self, namespace: setattr(self, 'active', object()))
    recorder = capture.NormProfile(dict(source_sha256={'source': 'hash'}), tmp_path)
    recorder.start(dict(policy=SimpleNamespace(modules=lambda: [module]), torch=torch, rank=2, repetition=1))
    inputs = torch.randn(1, 13, 256, dtype=torch.bfloat16)
    class Context:
        has_weight, eps, needs_input_grad, unpacks = False, 1e-6, (True, False, False, False), 0
        @property
        def saved_tensors(self):
            self.unpacks += 1
            assert self.unpacks == 1
            return (inputs,)
    ctx = Context()
    assert RetiredChunks.backward(ctx, inputs)[0] is inputs
    assert ctx.unpacks == 1 and len(list(tmp_path.glob('*.safetensors'))) == 1
