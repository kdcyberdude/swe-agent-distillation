"""CPU draft checks only; no claim for real DTensor/FSDP/checkpoint execution."""
import ast
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import runpy
import struct
from types import SimpleNamespace
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[3]
R = Path(__file__).parent


def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def definitions(text): return {n.name: n for n in ast.parse(text).body if isinstance(n, (ast.ClassDef, ast.FunctionDef))}
def dump(node): return ast.dump(node, include_attributes=False)


class DefaultLoader(ast.NodeTransformer):
    def visit_If(self, node):
        if isinstance(node.test, ast.Name) and node.test.id == 'backward_only':
            return [self.visit(item) for item in node.orelse]
        return self.generic_visit(node)


def main():
    os.sched_setaffinity(0, {28, 29}); torch.set_num_threads(2)
    native = ROOT / 'grpo_workstation_lab/adapters/qat_actor_native_marlin_linear_v4.py'
    loader = ROOT / 'grpo_workstation_lab/adapters/qat_bf16_recomputed_policy_v1.py'
    old, new = definitions(native.read_text()), definitions((R / 'sft31-layer-backward-native-v1.draft.py').read_text())
    unchanged = ['NativeMarlinFixedBase', '_native_forward', '_native_prepared', '_cpu_input_layout',
                 'clear_native_marlin_gpu_cache', 'select_native_marlin_base']
    assert all(dump(old[key]) == dump(new[key]) for key in unchanged)
    new_route = new['native_marlin_fixed_base']; assert isinstance(new_route.body[0], ast.If)
    new_route.body = new_route.body[1:]
    assert dump(new_route) == dump(old['native_marlin_fixed_base'])
    a = definitions(loader.read_text())['init_policy']
    b = definitions((R / 'sft31-layer-backward-loader-v1.draft.py').read_text())['init_policy']
    assert b.args.kwonlyargs[0].arg == 'backward_only' and b.args.kw_defaults[0].value is False
    b.args.kwonlyargs, b.args.kw_defaults = [], []
    b = DefaultLoader().visit(b)
    assert dump(a) == dump(b), 'Default loader/math/trainable parameter path must be unchanged'
    helper = R / 'sft31_layer_backward_owner_v1.draft.py'
    namespace = runpy.run_path(str(helper))
    descriptors = [('odd', 13, 8), ('even', 12, 6), ('small', 7, 4)]
    references = {stem: (torch.arange(n * k).reshape(n, k) / 64).to(torch.bfloat16)
                  for stem, n, k in descriptors}
    rank_major = []
    for rank in range(6):
        pieces = []
        for stem, n, k in descriptors:
            rows = math.ceil(n / 6); begin = rank * rows
            padded = torch.zeros(rows, k, dtype=torch.bfloat16)
            source = references[stem][begin:begin + rows]
            padded[:source.shape[0]].copy_(source); pieces.append(padded.reshape(-1))
        rank_major.append(torch.cat(pieces))
    decoded = namespace['unpack_projection_batch'](torch.cat(rank_major), descriptors)
    assert all(torch.equal(decoded[k].view(torch.uint8), v.view(torch.uint8)) and decoded[k].is_contiguous()
               for k, v in references.items())
    owner = namespace['LayerOwner'].__new__(namespace['LayerOwner'])
    owner.phase, owner.current, owner.full = 'training', 2, {'test': references['odd']}
    owner.expected, owner.cursor, owner.compute_stream = [2, 1, 0], 0, 123
    with patch.object(torch.cuda, 'current_stream', return_value=SimpleNamespace(cuda_stream=123)):
        assert owner.weight(2, 'test') is references['odd']
        try: owner.acquire(1)
        except AssertionError: pass
        else: raise AssertionError('Out-of-order acquire accepted')
        owner.release(); assert owner.current is None and not owner.full
        try: owner.weight(2, 'test')
        except AssertionError: pass
        else: raise AssertionError('Released weight remained usable')
    checkpoint = ROOT / 'models/gemma-4-31b-it-qat-w4a16-ct/model.safetensors'
    with checkpoint.open('rb') as stream: header_raw = stream.read(struct.unpack('<Q', stream.read(8))[0])
    counts, padded_bytes = {}, {}
    for key, value in json.loads(header_raw).items():
        if key.startswith('model.language_model.layers.') and key.endswith('.weight_packed'):
            layer = int(key.split('.')[3]); n, packed_k = value['shape']; k = packed_k * 8
            counts[layer] = counts.get(layer, 0) + 1
            padded_bytes[layer] = padded_bytes.get(layer, 0) + math.ceil(n / 6) * 6 * k * 2
    assert sum(counts.values()) == 410 and len(counts) == 60
    assert max(padded_bytes.values()) == 1068039168
    assert sum(padded_bytes.values()) == 58578401280
    assert not torch.cuda.is_initialized()
    report = {'status': 'PASS', 'scope': 'Default-branch AST, CPU byte layout and phase guards only; real DTensor metadata/loading, FSDP hooks, non-reentrant checkpoint and CUDA memory remain UNQUALIFIED',
        'cuda_initialized': False, 'native_original_definitions_unchanged': unchanged,
        'default_native_route_AST_equal': True, 'default_loader_AST_equal': True,
        'CPU_unpack_byte_equal': True, 'ordered_lease_guards': True,
        'projection_count': 410, 'layer_count': 60, 'logical_padded_BF16_bytes_per_layer': padded_bytes,
        'source_sha256': {str(p): digest(p) for p in (Path(__file__), helper, native, loader,
            R / 'sft31-layer-backward-native-v1.draft.py', R / 'sft31-layer-backward-loader-v1.draft.py',
            R / 'sft31-layer-backward-owner-v1.patch')},
        'checkpoint_header_sha256': hashlib.sha256(header_raw).hexdigest(),
        'peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024}
    assert report['peak_rss_bytes'] <= 2 * 1024**3
    with (R / 'sft31-layer-backward-owner-v1-cpu-checks.json').open('x') as stream: json.dump(report, stream, indent=2)
    print(json.dumps({'status': report['status'], 'peak_rss_bytes': report['peak_rss_bytes']}))


if __name__ == '__main__': main()
