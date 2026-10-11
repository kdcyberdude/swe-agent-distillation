"""CPU-only native forward construction and actual raw-owner rejection proof."""
import ast
from collections import UserDict
import difflib
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import sys
import time
from types import SimpleNamespace as NS


def main():
    assert os.sched_getaffinity(0) == {44}
    resource.setrlimit(resource.RLIMIT_AS, (512 * 2**20, 512 * 2**20))
    resource.setrlimit(resource.RLIMIT_CPU, (180, 180))
    sys.dont_write_bytecode = True
    began = time.monotonic(); reads = 0
    def audit(event, args):
        nonlocal reads
        if event == 'import':
            assert args[0].split('.')[0] not in ('torch', 'numpy', 'triton', 'safetensors', 'pynvml')
        if event in ('subprocess.Popen', 'socket.connect'):
            raise AssertionError('No processes/network')
        if event == 'open' and isinstance(args[0], (str, bytes, os.PathLike)):
            path = Path(os.fsdecode(args[0])); mode = args[1]
            if isinstance(mode, str) and not any(c in mode for c in 'wax+') and path.is_file():
                size = path.stat().st_size
                assert path.suffix not in ('.safetensors', '.pt', '.pth', '.bin')
                assert size < 2**20 and reads + size <= 32 * 2**20
                reads += size
    sys.addaudithook(audit)
    here = Path(__file__).resolve().parent; prefix = 'sft31-32k-context-resume-20261011-grouped-'
    path = here / (prefix + 'source-v1.py')
    spec = importlib.util.spec_from_file_location('source_proposal', path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    original = module.native_forward(); changed = module.grouped_forward(original, enabled=True)
    assert module.grouped_forward(original) == original
    assert 'UserDict()' in changed and 'Gemma4TextModelOutputWithPast(' in changed
    assert changed.count('shared_kv_states=shared_kv_states,') == original.count('shared_kv_states=shared_kv_states,')
    outcomes = []
    for source in (original, changed):
        calls, chunks = [], []
        supplied_shared = UserDict(); position_ids = object()
        masks = {'full_attention': object(), 'sliding_attention': object()}
        rope = {key: object() for key in masks}
        kinds = ['sliding_attention'] * 60
        for i in range(5, 60, 6): kinds[i] = 'full_attention'
        class Layer:
            gradient_checkpointing = True
            def __init__(self, index): self.index = index
            def __call__(self, hidden, per_layer, **kwargs):
                assert per_layer is None
                assert kwargs['shared_kv_states'] is supplied_shared
                assert kwargs['position_ids'] is position_ids
                assert kwargs['attention_mask'] is masks[kinds[self.index]]
                assert kwargs['position_embeddings'] is rope[kinds[self.index]]
                assert kwargs['past_key_values'] is None
                assert kwargs['sentinel'] == 23
                calls.append(self.index)
                return hidden + self.index + 1
        def checkpoint(function, hidden, start, **kwargs):
            assert kwargs == dict(use_reentrant=False, early_stop=False)
            chunks.append(start)
            return function(hidden, start)
        model = NS(training=True, hidden_size_per_layer_input=0,
            config=NS(num_hidden_layers=60, num_kv_shared_layers=0, layer_types=kinds),
            unique_layer_types=list(masks), layers=[Layer(i) for i in range(60)],
            rotary_emb=lambda hidden, positions, kind: rope[kind], norm=lambda x: x)
        namespace = dict(UserDict=UserDict, Gemma4TextModelOutputWithPast=NS, _sft32k_checkpoint=checkpoint)
        exec(compile('from __future__ import annotations\n' + source, str(path) + ':native_function_only', 'exec'), namespace)
        result = namespace['forward'](model, inputs_embeds=0, attention_mask=masks,
            position_ids=position_ids, use_cache=False, shared_kv_states=supplied_shared,
            return_shared_kv_states=True, sentinel=23)
        assert result.last_hidden_state == 1830 and result.shared_kv_states is supplied_shared
        assert calls == list(range(60))
        outcomes.append(chunks)
    assert outcomes == [[], list(range(0, 60, 4))]
    owner_path = here / 'sft31-current-P2P-two-buffer-prefetch-resume-20261010-candidate-v1.py'
    owner_source = owner_path.read_text()
    cls = next(n for n in ast.walk(ast.parse(owner_source)) if isinstance(n, ast.ClassDef) and n.name == 'TwoBufferOwner')
    node = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'enter_layer')
    entry = ast.get_source_segment(owner_source, node)
    def require(ok, message):
        if not ok: raise ValueError(message)
    namespace = {'require': require}
    exec(compile(entry, str(owner_path) + ':actual_guard_only', 'exec'), namespace)
    owner = NS(active=True, phase='backward', retention_required=False,
        visits=[('forward', 59)], visit_index=0, phase_order=tuple(range(59, -1, -1)))
    try:
        namespace['enter_layer'](owner, 56)
    except ValueError as error:
        assert str(error) == 'Original monotonic layer sequence'
        blocker = str(error)
    else:
        raise AssertionError('Grouped replay should be rejected before a raw gather')
    restored_mlp = module.restored_mlp_forward()
    assert 'checkpoint(self._original_forward, self, part,' in restored_mlp
    assert 'use_reentrant=False, preserve_rng_state=False)' in restored_mlp
    assert '_gate_up_base_cache' not in restored_mlp
    (here / (prefix + 'native-forward-v1.py')).write_text('from __future__ import annotations\n\n' + changed + '\n')
    (here / (prefix + 'MLP-forward-v1.py')).write_text('from __future__ import annotations\n\n' + restored_mlp + '\n')
    diff = ''.join(difflib.unified_diff(original.splitlines(True), changed.splitlines(True),
        fromfile='installed/Gemma4TextModel.forward', tofile='held/group4/Gemma4TextModel.forward'))
    (here / (prefix + 'native-forward-v1.diff')).write_text(diff)
    report = dict(schema='grouped32K_native_source_and_first_blocker_v1', passed=True,
        source_only=True, framework_imported=False, GPU_calls=0,
        actual_autograd_or_FSDP_runtime_test=False, runtime_eligible=False,
        exact_native_forward_inverse=True, native_UserDict_and_output_type_retained=True,
        forward_stub_layers=list(range(60)), group_starts=outcomes[1],
        position_mask_rope_KV_object_identity_preserved_in_forward_stub=True,
        exact_original_nested_MLP_body=True, raw_owner_first_expected_backward_layer=59,
        grouped_outer_first_required_layer=56, actual_owner_guard_error=blocker,
        collective_calls_in_guard_proof=0, source_bytes_read=reads, seconds=time.monotonic()-began,
        inspected_sources=[dict(path=str(p), bytes=p.stat().st_size, sha256=hashlib.sha256(p.read_bytes()).hexdigest())
            for p in (module.MODEL, module.MLP, owner_path)])
    (here / (prefix + 'proof-v1.json')).write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
