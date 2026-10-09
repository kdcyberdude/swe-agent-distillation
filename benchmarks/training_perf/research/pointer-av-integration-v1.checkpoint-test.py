"""CPU-only real non-reentrant checkpoint replay accounting proof."""
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.utils.checkpoint import checkpoint


def load(name, path):
    spec = spec_from_file_location(name, str(path))
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    torch.set_num_threads(2)
    directory = Path(__file__).resolve().parent
    root = directory.parents[2]
    wrapper_path = root / "benchmarks/training_perf/window_pointer_av.py"
    counter_path = root / "benchmarks/gpu_setup/flops.py"
    wrapper = load("pointer_checkpoint_runtime", wrapper_path)
    counter = load("pointer_checkpoint_counter", counter_path)
    phases = []
    arithmetic = counter.MatrixArithmetic("cpu")

    def mocked_forward(probability, value, tokens):
        phases.append(arithmetic.phase)
        return torch.zeros((1, 8, probability.shape[2], 64, 256), dtype=torch.bfloat16)

    wrapper.extension = lambda: SimpleNamespace(forward=mocked_forward)

    class OuterAttention(torch.autograd.Function):
        @staticmethod
        def forward(ctx, probability, value, tokens):
            output = wrapper.pointer_av(probability, value, tokens)
            ctx.save_for_backward(probability, value)
            return output

        @staticmethod
        def backward(ctx, gradient):
            probability, value = ctx.saved_tensors
            return None, torch.zeros_like(value), None

    checks = []
    for tokens in [7402, 8166]:
        blocks = (tokens + 63) // 64
        probability = torch.empty((1, 8, blocks, 64, 577))
        value = torch.empty((1, 1, tokens, 256), dtype=torch.bfloat16, requires_grad=True)
        expected = 2 * 8 * blocks * 64 * (640 + tokens % 64) * 256
        arithmetic = counter.MatrixArithmetic("cpu")
        phases.clear()
        with arithmetic:
            output = checkpoint(OuterAttention.apply, probability, value, tokens, use_reentrant=False)
            arithmetic.phase = "backward"
            output.float().sum().backward()
        assert phases == ["forward", "backward"], phases
        assert arithmetic.executed == {"forward": expected, "backward": expected}
        assert arithmetic.pointer_av_calls == {"forward": 1, "backward": 1}
        assert arithmetic.aten_calls == {"forward": 0, "backward": 0}
        assert value.grad is not None and torch.count_nonzero(value.grad) == 0
        checks.append({"tokens": tokens, "observed_extension_phases": list(phases),
                       "covered_matrix_flops": dict(arithmetic.executed),
                       "pointer_calls": dict(arithmetic.pointer_av_calls),
                       "aten_calls": dict(arithmetic.aten_calls)})
        del probability, value, output
    assert not torch.cuda.is_initialized()
    report = {"scope": "Mocked primitive output under actual non-reentrant checkpoint; verifies dispatcher accounting during replay, not CUDA arithmetic or full-model quality",
              "checks": checks, "cuda_context_created": False,
              "source_sha256": {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                                for path in [wrapper_path, counter_path, Path(__file__).resolve()]}}
    with (directory / "pointer-av-integration-v1.checkpoint-verification.json").open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
