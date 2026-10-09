"""Bounded actual-checkpoint CPU bytes/layout and unchanged-owner protocol proof."""
import argparse
import ast
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import resource
import time
from types import SimpleNamespace
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(output):
    begun = time.monotonic()
    assert os.sched_getaffinity(0) == {34, 35}
    import torch
    from safetensors import safe_open
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    draft_path = HERE / 'sft31-packed-layer-owner-v1.draft.py'
    spec = importlib.util.spec_from_file_location('packed_cpu_proof', draft_path)
    draft = importlib.util.module_from_spec(spec); spec.loader.exec_module(draft)
    plan_path = HERE / 'sft31-layer-owner-checkpoint-probe-v1-plan.json'
    plan = json.loads(plan_path.read_text())
    trace_path = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs/sft31_layer_owner_backward_trace_v1_r1/worker/control/rank2.backward.json'
    reference = json.loads(trace_path.read_text())['represented_weight_sha256']
    checkpoint = Path(plan['checkpoint_identity']['path'])
    st = checkpoint.stat()
    assert [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns] == plan['checkpoint_identity']['stat']
    with checkpoint.open('rb') as stream:
        header_bytes = stream.read(int.from_bytes(stream.read(8), 'little'))
    assert hashlib.sha256(header_bytes).hexdigest() == plan['checkpoint_identity']['header_sha256']
    header = json.loads(header_bytes)
    rows, layer_rows = [], []
    def entries(projections):
        return [(p['stem'], SimpleNamespace(weight=SimpleNamespace(shape=p['shape'])), 0) for p in projections]
    with safe_open(checkpoint, framework='pt', device='cpu') as reader:
        for layer in plan['layers']:
            descriptors, local_bytes = draft.packed_descriptors(entries(layer['projections']))
            layer_rows.append({'layer': layer['actual_layer'], 'local_padded_packed_bytes': local_bytes,
                'logical_padded_packed_gather_bytes': 6 * local_bytes,
                'logical_padded_dense_gather_bytes': layer['padded_gather_output_bytes'],
                'retained_current_dense_bytes': layer['dense_bf16_bytes']})
            for descriptor in descriptors:
                stem, n, k = descriptor['stem'], descriptor['n'], descriptor['k']
                assert header[stem + '.weight_packed']['dtype'] == 'I32'
                assert header[stem + '.weight_packed']['shape'] == [n, k // 8]
                assert header[stem + '.weight_scale']['dtype'] == 'BF16'
                assert header[stem + '.weight_scale']['shape'] == [n, k // 32]
                one, width = draft.packed_descriptors(entries([{'stem': stem, 'shape': [n, k]}]))
                local = [draft.pack_local_cpu(reader, one, rank) for rank in range(6)]
                q, scales = draft.unpack_projection_packed(torch.cat(local), one[0], width)
                original_q = reader.get_tensor(stem + '.weight_packed')
                original_s = reader.get_tensor(stem + '.weight_scale')
                assert torch.equal(q.view(torch.uint8), original_q.view(torch.uint8))
                assert torch.equal(scales.view(torch.uint8), original_s.view(torch.uint8))
                digest = hashlib.sha256()
                # FP32 original row/group32 product, then represented BF16 RTNE;
                # row blocks avoid giant unpack/FP32/full-weight CPU duplicates.
                for first in range(0, n, 128):
                    nibble = ((q[first:first + 128, :, None] >> (torch.arange(8) * 4)) & 15).reshape(-1, k)
                    represented = ((nibble - 8).float() * scales[first:first + 128].float().repeat_interleave(32, dim=1)).to(torch.bfloat16)
                    digest.update(memoryview(represented.view(torch.uint8).numpy()).cast('B'))
                actual = digest.hexdigest()
                assert actual == reference[stem]['sha256'], 'Original represented bytes changed: ' + stem
                padding_rows = math.ceil(n / 6) * 6 - n
                for rank, value in enumerate(local):
                    count = max(0, min(one[0]['padded_rows'], n - rank * one[0]['padded_rows']))
                    rawq = value[:one[0]['q_bytes']].view(torch.int32).reshape(one[0]['padded_rows'], k // 8)
                    raws = value[one[0]['q_bytes']:].view(torch.bfloat16).reshape(one[0]['padded_rows'], k // 32)
                    assert not rawq[count:].ne(0).any() and not raws[count:].ne(0).any()
                rows.append({'stem': stem, 'shape': [n, k], 'packed_q_and_scales_byte_exact': True,
                    'represented_bf16_sha256': actual, 'matches_actual_control_weight': True,
                    'padding_rows': padding_rows, 'padding_q_and_scales_zero': True})
                del local, q, scales, original_q, original_s, nibble, represented, rawq, raws, value
                assert time.monotonic() - begun < 100, 'CPU proof bounded100s worker budget'
                assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 <= 2 * 1024**3
    # Multi-projection offsets use the same real geometry; synthetic data keeps
    # this focused test below the standalone CPU RSS cap.
    tiny = [{'stem': 'odd', 'shape': [13, 64]}, {'stem': 'tail', 'shape': [7, 128]}]
    tensors = {}
    for i, p in enumerate(tiny):
        n, k = p['shape']
        tensors[p['stem'] + '.weight_packed'] = torch.arange(n * k // 8, dtype=torch.int32).reshape(n, k // 8) + i
        tensors[p['stem'] + '.weight_scale'] = torch.arange(n * k // 32).reshape(n, k // 32).to(torch.bfloat16)
    reader = SimpleNamespace(get_slice=lambda key: tensors[key])
    descriptors, width = draft.packed_descriptors(entries(tiny))
    gathered = torch.cat([draft.pack_local_cpu(reader, descriptors, rank) for rank in range(6)])
    for row in descriptors:
        q, scales = draft.unpack_projection_packed(gathered, row, width)
        assert torch.equal(q, tensors[row['stem'] + '.weight_packed'])
        assert torch.equal(scales, tensors[row['stem'] + '.weight_scale'])
    module = SimpleNamespace(weight=SimpleNamespace(_version=3, requires_grad=False, dtype=torch.bfloat16, device=torch.device('cpu')))
    owner = SimpleNamespace(compute_stream=17, phase='training', cursor=0, expected=[5, 4], entries={5: [('test', module, 3)]}, device=torch.device('cpu'))
    with patch.object(torch.cuda, 'current_stream', return_value=SimpleNamespace(cuda_stream=17)):
        draft.validate_entry(owner, 5)
        for mutation in ('order', 'version', 'device', 'phase'):
            if mutation == 'order': owner.expected = [4, 5]
            if mutation == 'version': module.weight._version = 4
            if mutation == 'device': module.weight.device = torch.device('meta')
            if mutation == 'phase': owner.phase = 'idle'
            try:
                draft.validate_entry(owner, 5)
            except AssertionError:
                pass
            else:
                raise AssertionError('Invalid owner protocol admitted: ' + mutation)
            owner.expected, module.weight._version, module.weight.device, owner.phase = [5, 4], 3, torch.device('cpu'), 'training'
    with patch.object(torch.cuda, 'current_stream', return_value=SimpleNamespace(cuda_stream=18)):
        try: draft.validate_entry(owner, 5)
        except AssertionError: pass
        else: raise AssertionError('Foreign stream admitted')
    tree = ast.parse(draft_path.read_text())
    assert sum(isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'all_gather_into_tensor' for node in ast.walk(tree)) == 1
    assigned = [node.targets[0].attr for node in ast.walk(tree) if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Attribute) and isinstance(node.targets[0].value, ast.Name) and node.targets[0].value.id == 'owner']
    assert assigned == ['acquire', 'packed_transport'], 'Original owner arithmetic/hooks were overwritten'
    assert not torch.cuda.is_initialized()
    report = {'schema': 'sft31_packed_layer_owner_cpu_proof_v1', 'status': 'CPU_BYTE_PROTOCOL_PASS_GPU_UNQUALIFIED',
        'projection_checks': rows, 'layers': layer_rows,
        'resident_local_packed_bytes': sum(row['local_padded_packed_bytes'] for row in layer_rows),
        'tests': ['All13 real original-axis padded q/scales reconstruct byte-exact', 'All13 streaming representedBF16 hashes equal actual control weights',
            'Mixed projection offsets/odd shard tails', 'Layer order/version/device/phase/stream rejection', 'Exactly one weight-data collective call site',
            'Only owner.acquire replaced; original saved slot/hooks/release/VJP unchanged', 'No CUDA context'],
        'original_checkpoint_header_sha256': plan['checkpoint_identity']['header_sha256'],
        'evidence_sha256': {str(draft_path): sha(draft_path), str(Path(__file__).resolve()): sha(__file__), str(plan_path): sha(plan_path), str(trace_path): sha(trace_path)},
        'CPU_affinity': sorted(os.sched_getaffinity(0)), 'CPU_threads': 2,
        'wall_seconds': time.monotonic() - begun, 'peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        'cuda_initialized': False, 'training_quality': 'unmeasured', 'whole_training_speedup': None}
    assert report['resident_local_packed_bytes'] == draft.MAX_RESIDENT_LOCAL_BYTES
    with output.open('x') as stream:
        json.dump(report, stream, indent=2); stream.write('\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    main(parser.parse_args().output)
