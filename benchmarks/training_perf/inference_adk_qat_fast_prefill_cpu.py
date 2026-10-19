"""Exercise pinned native fast-prefill row routing on CPU, with fixture decoders.

No model arithmetic, native-config bypass, CUDA or quality qualification.
"""
import argparse
import ast
from dataclasses import dataclass, replace
import hashlib
import json
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace as NS


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


@dataclass
class Descriptor:
    num_tokens: int
    cg_mode: str = 'NONE'
    num_ubatches: int = 1


class Metadata:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


def run(source_report, output):
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    import numpy as np
    import torch
    torch.set_num_threads(1)
    report = json.loads(source_report.read_text())
    assert report['passed'] and not report['GPU_admitted']
    source = {}
    for name, item in report['source_manifest'].items():
        path = Path(item['path'])
        assert sha(path) == item['sha256']
        source[name] = ast.parse(path.read_text())
    module = ModuleType('native_fast_prefill_CPU_fixture')
    sys.modules[module.__name__] = module
    namespace = module.__dict__
    context = NS(attn_metadata=None, batch_descriptor=None)
    namespace.update(torch=torch, np=np, dataclass=dataclass, replace=replace,
        CUDAGraphMode=NS(FULL='FULL'), KVSharingFastPrefillMetadata=Metadata,
        get_forward_context=lambda: context)
    attn = source['v1/worker/gpu/attn_utils.py']
    nodes = [node for node in attn.body if isinstance(node, ast.ClassDef)
        and node.name in ('FastPrefillHelper', 'FastPrefillBatchMetadata')]
    target = next(node for node in source['model_executor/models/gemma4.py'].body
        if isinstance(node, ast.ClassDef) and node.name == 'Gemma4Model')
    forward = next(node for node in target.body
        if isinstance(node, ast.FunctionDef) and node.name == 'fast_prefill_forward')
    future = ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[future, *nodes, forward], type_ignores=[])),
        '<pinned-native-fast-prefill-CPU>', 'exec'), namespace)
    rows = []
    # Include mixed prefill/verification, all rejection positions, ragged batches,
    # capture padding, a long chunk and the native FULL/microbatch bypasses.
    cases = [([8192], [1], True, 'NONE', 1), ([8192, 5, 17], [1, 5, 1], True, 'NONE', 1),
        ([31, 32, 33, 1], [1, 1, 1, 1], True, 'NONE', 1),
        ([5] * 64, [5] * 64, False, 'NONE', 1),
        ([17, 5], [1, 5], True, 'FULL', 1), ([17, 5], [1, 5], True, 'NONE', 2)]
    for index, (lengths, counts, has_prefill, mode, ubatches) in enumerate(cases):
        tokens, requests = sum(lengths), len(lengths)
        ends = np.cumsum(lengths)
        selected = [position for end, count in zip(ends, counts, strict=True)
            for position in range(int(end) - count, int(end))]
        indices = torch.tensor(selected, dtype=torch.int64)
        calls = []
        def dispatch(**kwargs):
            calls.append(kwargs)
            return Descriptor(min(tokens, ((kwargs['num_tokens'] + 31) // 32) * 32))
        manager = NS(device='cpu', dispatch=dispatch)
        helper = namespace['FastPrefillHelper'](manager, tokens)
        # Stale buffer values would be out of range if native tail fill failed.
        helper.logits_indices_buf.fill_(tokens + 1000)
        desc = Descriptor(tokens, mode, ubatches)
        metadata = helper.prepare(indices, requests, np.array([0, *np.cumsum(counts)], dtype=np.int32),
            has_prefill, desc)
        active = has_prefill and mode != 'FULL' and ubatches == 1
        assert (metadata is not None) == active
        if active:
            padded = metadata.logits_indices_padded
            assert torch.equal(padded[:len(indices)], indices)
            assert (padded[len(indices):] == indices[-1]).all()
            assert metadata.max_logits_per_req == max(counts) and len(calls) == 1
            context.attn_metadata = {'cross': Metadata(logits_indices_padded=padded,
                num_logits_indices=metadata.num_logits_indices)}
        else:
            assert not calls
            context.attn_metadata = {'cross': object()}
        context.batch_descriptor = desc
        positions = torch.arange(tokens, dtype=torch.int64)
        inputs = torch.arange(tokens * 8, dtype=torch.float64).reshape(tokens, 8)
        ple = torch.arange(tokens * 6, dtype=torch.float64).reshape(tokens, 3, 2)
        cross_calls = []
        def self_decoder(**kwargs):
            return kwargs['inputs_embeds'] * 2 + kwargs['positions'][:, None], kwargs['per_layer_inputs']
        def cross_decoder(pos, hidden, per_layer):
            cross_calls.append((len(pos), context.batch_descriptor))
            return hidden * 3 + pos[:, None] + per_layer[:, 1, :1]
        model = NS(layers=[NS(self_attn=NS(attn=NS(layer_name='cross')))],
            positions=torch.zeros_like(positions), hidden_states=torch.zeros_like(inputs),
            per_layer_inputs=torch.zeros_like(ple), self_decoder=self_decoder, cross_decoder=cross_decoder)
        control_hidden, control_ple = self_decoder(inputs_embeds=inputs, positions=positions, per_layer_inputs=ple)
        expected = control_hidden * 3 + positions[:, None] + control_ple[:, 1, :1]
        actual = namespace['fast_prefill_forward'](model, None, positions, inputs, ple)
        assert torch.equal(actual[indices], expected[indices])
        assert context.batch_descriptor is desc and cross_calls
        expected_rows = len(metadata.logits_indices_padded) if active else tokens
        assert cross_calls[-1][0] == cross_calls[-1][1].num_tokens == expected_rows
        terminal_cases = 0
        for end, count in zip(ends, counts, strict=True):
            for rejected in range(count):
                terminal = int(end) - rejected - 1
                assert terminal in selected and torch.equal(actual[terminal], expected[terminal])
                terminal_cases += 1
        all_rows_equal = torch.equal(actual, expected)
        if active and len(set(selected)) < tokens:
            assert not all_rows_equal
        else:
            assert all_rows_equal
        rows.append(dict(case=index, lengths=lengths, logits_counts=counts,
            active=active, native_cross_decoder_rows=expected_rows, terminal_cases=terminal_cases,
            all_selected_rows_equal=True, all_rows_equal=all_rows_equal, descriptor_restored=True))
    assert not torch.cuda.is_initialized()
    result = dict(passed=True, cases=rows, CUDA_initialized=False, model_arithmetic_mocked=True,
        source_report_sha256=sha(source_report), worker_sha256=sha(Path(__file__)),
        scope='Exact pinned native FastPrefillHelper/metadata and Gemma4Model.fast_prefill_forward bodies '
            'run on CPU tensors. Decoder arithmetic and graph descriptors/metadata wrapping are fixtures. '
            'Selected target/MTP-terminal row routing, padding and bypasses only. Native configuration '
            'still rejects MTP+fast-prefill. No CUDA, native model, verifier, numerical or task-quality proof.')
    with output.open('x') as stream:
        stream.write(json.dumps(result, indent=2) + '\n')
    print(json.dumps(dict(passed=True, cases=len(rows), terminal_cases=sum(row['terminal_cases'] for row in rows),
        CUDA_initialized=False, native_model_qualified=False)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-report', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.source_report, args.output)
