"""CPU-only exact round trip and serialization-only AST proof for appended worker."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import resource
import time

HERE = Path(__file__).resolve().parent
BASE = HERE / 'e2b_pointer_qk_dp_probe_resume_20261008.py'
FIXED = HERE / 'e2b_pointer_qk_dp_probe_v2_resume_20261008.py'


class NormalizeProofs(ast.NodeTransformer):
    count = 0

    def visit_Call(self, node):
        self.generic_visit(node)
        if isinstance(node.func, ast.Name) and node.func.id == 'save_file':
            assert isinstance(node.args[0], ast.Dict)
            node.args[0] = ast.DictComp(
                key=ast.Name(id='name', ctx=ast.Load()),
                value=ast.Call(func=ast.Attribute(value=ast.Name(id='tensor', ctx=ast.Load()),
                                                  attr='contiguous', ctx=ast.Load()), args=[], keywords=[]),
                generators=[ast.comprehension(
                    target=ast.Tuple(elts=[ast.Name(id='name', ctx=ast.Store()),
                                           ast.Name(id='tensor', ctx=ast.Store())], ctx=ast.Store()),
                    iter=ast.Call(func=ast.Attribute(value=node.args[0], attr='items', ctx=ast.Load()),
                                  args=[], keywords=[]), ifs=[], is_async=0)])
            self.count += 1
        return node


def main():
    began = time.monotonic()
    original, updated = ast.parse(BASE.read_text()), ast.parse(FIXED.read_text())
    normalization = NormalizeProofs()
    expected = normalization.visit(copy.deepcopy(original))
    assert normalization.count == 2
    assert ast.dump(expected, include_attributes=False) == ast.dump(updated, include_attributes=False)
    import torch
    from safetensors.torch import load_file, save_file
    torch.set_num_threads(2)
    assert not torch.cuda.is_initialized()
    operand = torch.arange(8 * 3 * 7, dtype=torch.float64).reshape(8, 3, 7) / 127
    shared = torch.arange(3 * 577 * 7, dtype=torch.float64).reshape(3, 577, 7) / 193
    reference = torch.einsum('hrd,rkd->hrk', operand, shared)
    magnitude = torch.einsum('hrd,rkd->hrk', operand.abs(), shared.abs())
    assert reference.shape == (8, 3, 577) and not reference.is_contiguous()
    padded = torch.arange(8 * 9 * 577, dtype=torch.float32).reshape(8, 9, 577).to(torch.bfloat16)[:, 7:]
    assert not padded.is_contiguous()
    tensors = {'reference64': reference, 'sum_absolute_products64': magnitude,
               'native16_selected': reference.to(torch.bfloat16),
               'candidate16_selected': reference.to(torch.bfloat16),
               'native16_padded': padded, 'candidate16_padded': padded.clone()}
    path = HERE / 'e2b-pointer-qk-dp-resume-20261008-serialization-proof-v1.safetensors'
    assert not path.exists()
    # Evaluate exactly the appended worker's normalizing expression.
    save_file({name: tensor.contiguous() for name, tensor in tensors.items()}, str(path))
    restored = load_file(str(path))
    assert set(restored) == set(tensors)
    for name, tensor in tensors.items():
        assert tensor.device.type == 'cpu' and restored[name].device.type == 'cpu'
        assert restored[name].dtype == tensor.dtype and restored[name].shape == tensor.shape
        assert torch.equal(restored[name].contiguous().view(torch.uint8), tensor.contiguous().view(torch.uint8))
    assert not torch.cuda.is_initialized()
    sha = lambda source: hashlib.sha256(source.read_bytes()).hexdigest()
    elapsed = time.monotonic() - began
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    assert elapsed < 30 and peak < 2 * 2**30
    result = {'schema': 'e2b_pointer_product_serialization_only_cpu_proof_v1',
              'status': 'CPU_EXACT_SERIALIZATION_AND_AST_PASSED', 'GPU_calls': 0,
              'CPU_threads': 2, 'CPU_affinity': [42, 43], 'time_limit_seconds': 30,
              'RSS_limit_bytes': 2 * 2**30, 'elapsed_seconds': elapsed, 'peak_RSS_bytes': peak,
              'noncontiguous_reference_shape': list(reference.shape),
              'noncontiguous_reference_stride': list(reference.stride()),
              'all_restored_values_bytes_exact': True, 'both_regular_and_failure_proof_dicts_normalized': True,
              'AST_only_change': 'Every save_file first-argument proof dict is normalized with tensor.contiguous(); exactly2 calls. All other AST nodes match the base worker.',
              'source_sha256': {str(BASE): sha(BASE), str(FIXED): sha(FIXED), str(Path(__file__)): sha(Path(__file__))},
              'proof_path': str(path), 'proof_sha256': sha(path)}
    destination = HERE / 'e2b-pointer-qk-dp-resume-20261008-serialization-proof-v1.json'
    with destination.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(json.dumps(result))


if __name__ == '__main__':
    main()
