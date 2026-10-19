"""Profile the unchanged native-pack recipe and retain small actual norm operands."""
import argparse
import hashlib
import inspect
from pathlib import Path
from types import FunctionType, SimpleNamespace

try:
    from . import large_sft_profile as profile
except ImportError:
    import large_sft_profile as profile

base = profile.base


def sample_rows(torch, value, count=128):
    while value.ndim < 4:
        value = value.unsqueeze(0)
    assert value.shape[0] == 1
    rows = value.numel() // value.shape[-1]
    indices = torch.linspace(0, rows - 1, min(rows, count), device=value.device).long()
    return value[0, indices // value.shape[2], indices % value.shape[2], :].detach().contiguous()


class NormProfile(profile.Profile):
    def start(self, namespace):
        super().start(namespace)
        if self.active is None:
            return
        torch = namespace['torch']
        functions = {inspect.getclosurevars(m.forward.__func__).nonlocals['RetiredChunks']
                     for m in namespace['policy'].modules() if hasattr(m, '_actor_eager_norm_stem')}
        assert len(functions) == 1
        self.function = functions.pop()
        self.original = self.function.__dict__['backward']
        self.captured = set()

        def backward(ctx, incoming):
            saved = ctx.saved_tensors
            inputs, weight = saved[0], saved[1] if ctx.has_weight else None
            key = (inputs.shape[-1], ctx.has_weight)
            if key not in self.captured:
                from safetensors.torch import save_file
                payload = dict(inputs=sample_rows(torch, inputs).cpu(),
                               incoming=sample_rows(torch, incoming).cpu())
                if weight is not None:
                    payload['weight'] = weight.detach().cpu().contiguous()
                path = self.output / f'norm-D{key[0]}-weighted{int(key[1])}.safetensors'
                save_file(payload, str(path))
                base.write(path.with_suffix('.json'), dict(
                    schema='large_sft_actual_norm_capture_v1', dimension=key[0], weighted=key[1],
                    input_shape=list(inputs.shape), incoming_stride=list(incoming.stride()),
                    sampling='128 evenly spaced rows; complete final dimension; represented BF16 bytes',
                    rank=namespace['rank'], update=namespace['repetition'],
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    source_sha256=self.plan['source_sha256']))
                self.captured.add(key)
            # A nonreentrant checkpoint allows each saved tensor one unpack.
            local = SimpleNamespace(saved_tensors=saved, has_weight=ctx.has_weight,
                                    eps=ctx.eps, needs_input_grad=ctx.needs_input_grad)
            return self.original.__func__(local, incoming)

        self.replacement = staticmethod(backward)
        self.function.backward = self.replacement

    def stop(self, namespace):
        if self.active is not None:
            assert self.function.__dict__['backward'] is self.replacement
            self.function.backward = self.original
        super().stop(namespace)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--rank', action='store_true')
    args = parser.parse_args()
    plan = profile.validate_plan(base.read(args.plan))
    if args.rank:
        function = FunctionType(profile.rank_main.__code__,
            {**profile.__dict__, 'Profile': NormProfile}, 'rank_main')
        function(plan, args.output)
    else:
        function = FunctionType(base.controller.__code__,
            {**base.__dict__, 'validate_plan': profile.validate_plan, 'ENTRY': Path(__file__).resolve()},
            'controller')
        function(args.plan.resolve(), args.output)


if __name__ == '__main__':
    main()
