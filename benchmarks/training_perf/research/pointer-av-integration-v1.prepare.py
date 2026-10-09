"""Create-only integration draft; never edits live benchmark dependencies."""
import ast
import difflib
import hashlib
import json
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[3]
    directory = Path(__file__).resolve().parent
    paths = ["benchmarks/training_perf/window_attention.py", "benchmarks/training_perf/fused_softmax.py",
             "benchmarks/training_perf/sft.py", "benchmarks/gpu_setup/flops.py"]
    original = {name: (root / name).read_text() for name in paths}
    modified = dict(original)
    wrapper = '''"""Frozen SM89 pointer-array AV primitive; no runtime compilation."""
from functools import lru_cache
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import torch


@lru_cache(maxsize=1)
def extension():
    path = Path(__file__).parent / "research/pointer-av-binaries-v2/e2b_pointer_av_research_v1.so"
    if hashlib.sha256(path.read_bytes()).hexdigest() != "9bee0106724b0b4c739b97e08d2b10a492c33c9143e2c0ffd1cdf2f9c96d0bcb":
        raise ValueError("Frozen pointer AV binary changed")
    spec = spec_from_file_location("e2b_pointer_av_research_v1", str(path))
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@torch.library.custom_op("gpu_setup::pointer_av", mutates_args=())
def pointer_av(probability32: torch.Tensor, value: torch.Tensor, tokens: int) -> torch.Tensor:
    return extension().forward(probability32, value, tokens)
'''
    name = paths[0]
    needle = '        if getattr(ctx, "packed_av", False):\n'
    assert modified[name].count(needle) == 1
    modified[name] = modified[name].replace(needle, '''        if getattr(ctx, "pointer_av", False):
            from window_pointer_av import pointer_av
            output = pointer_av(probability32, value, tokens)
            output = output.reshape(1, 8, tokens + tail, 256)[:, :, :tokens]
        elif getattr(ctx, "packed_av", False):
''')
    needle = '\n\nclass WindowPackedDQ(WindowScore):'
    modified[name] = modified[name].replace(needle, '''

class WindowPackedPointerAV(WindowPackedAV):
    @staticmethod
    def forward(ctx, query, key, value, mask):
        ctx.pointer_av = True
        return WindowPackedAV.forward(ctx, query, key, value, mask)
'''+needle)
    needle = '\n\ndef attention_window_dq_4090('
    modified[name] = modified[name].replace(needle, '''

def attention_window_pointer_av_4090(module, query, key, value, attention_mask, *, scaling,
                                   dropout=0., softcap=None, **kwargs):
    if not module.is_sliding or torch.cuda.get_device_capability(query.device) != (8, 9):
        from fused_softmax import attention_recompute
        return attention_recompute(module, query, key, value, attention_mask,
                                   scaling=scaling, dropout=dropout, softcap=softcap, **kwargs)
    validate(module, query, key, value, attention_mask, scaling, dropout, softcap)
    return WindowPackedPointerAV.apply(query, key, value, attention_mask), None
'''+needle)
    name = paths[1]
    modified[name] = modified[name].replace('window_dq_4090=False):', 'window_dq_4090=False, window_pointer_av_4090=False):')
    modified[name] = modified[name].replace('    if window_dq_4090:\n', '''    if window_pointer_av_4090:
        from window_attention import attention_window_pointer_av_4090
        gemma.eager_attention_forward = attention_window_pointer_av_4090
    elif window_dq_4090:
''')
    name = paths[2]
    modified[name] = modified[name].replace('"window_av_4090", "window_dq_4090"],', '"window_av_4090", "window_dq_4090", "window_pointer_av_4090"],')
    modified[name] = modified[name].replace('window_dq_4090=args.softmax == "window_dq_4090")', 'window_dq_4090=args.softmax == "window_dq_4090", window_pointer_av_4090=args.softmax == "window_pointer_av_4090")')
    name = paths[3]
    modified[name] = modified[name].replace('        self.aten_calls =', '        self.pointer_av_calls = {"forward": 0, "backward": 0}\n        self.aten_calls =', 1)
    modified[name] = modified[name].replace('        name = func._schema.name\n', '''        name = func._schema.name
        if name == "gpu_setup::pointer_av":
            probability, value, tokens = args
            if probability.device.type == value.device.type == self.device_type:
                width = 640 + tokens % 64
                self.executed[self.phase] += 2 * 8 * probability.shape[2] * 64 * width * 256
                self.pointer_av_calls[self.phase] += 1
''', 1)
    modified[name] = modified[name].replace('                "observed_aten_matrix_calls": self.aten_calls,', '                "observed_aten_matrix_calls": self.aten_calls,\n                "observed_pointer_av_calls": self.pointer_av_calls,')
    new_name = "benchmarks/training_perf/window_pointer_av.py"
    patch = []
    evidence = {"base_sources": {}, "draft_sources": {}, "scope": "CPU-only draft; apply by root only after source hash review and GPU ownership coordination"}
    for name in paths:
        ast.parse(modified[name])
        assert modified[name] != original[name]
        patch.extend(difflib.unified_diff(original[name].splitlines(True), modified[name].splitlines(True), fromfile="a/"+name, tofile="b/"+name))
        evidence["base_sources"][name] = hashlib.sha256(original[name].encode()).hexdigest()
        evidence["draft_sources"][name] = hashlib.sha256(modified[name].encode()).hexdigest()
        output = directory / ("pointer-av-integration-v1." + Path(name).name)
        with output.open("x") as stream:
            stream.write(modified[name])
    ast.parse(wrapper)
    patch.extend(difflib.unified_diff([], wrapper.splitlines(True), fromfile="/dev/null", tofile="b/"+new_name))
    evidence["draft_sources"][new_name] = hashlib.sha256(wrapper.encode()).hexdigest()
    with (directory / "pointer-av-integration-v1.window_pointer_av.py").open("x") as stream:
        stream.write(wrapper)
    with (directory / "pointer-av-integration-v1.patch").open("x") as stream:
        stream.write("".join(patch))
    with (directory / "pointer-av-integration-v1.sources.json").open("x") as stream:
        json.dump(evidence, stream, indent=2)
        stream.write("\n")
    print(evidence)


if __name__ == "__main__":
    main()
