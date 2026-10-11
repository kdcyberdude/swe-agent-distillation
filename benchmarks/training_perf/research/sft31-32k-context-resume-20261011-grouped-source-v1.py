"""Default-off exact native group4/MLP source proposal, not a live installer.

Current raw/FSDP route is incompatible. The emitted forward needs the caller's
checkpoint function bound as _sft32k_checkpoint; no module/global is patched.
"""
import ast
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
MODEL = ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/transformers/models/gemma4/modeling_gemma4.py'
MODEL_SHA = '299f43aa238020eee25c1c1acf9ffcf717c135320fc8e7b0dc7e9716688385b7'
MLP = ROOT / 'grpo_workstation_lab/adapters/qat_recomputed_mlp_policy_v1.py'
MLP_SHA = '441993369d1cc7748c9f1c290bdaeff39c9fe827dd8fb4ec726c73ca942a891b'


def pinned(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError('Exact installed source changed: ' + str(path))
    return data.decode()


def method(source, cls, name='forward'):
    owner = next(n for n in ast.parse(source).body if isinstance(n, ast.ClassDef) and n.name == cls)
    node = next(n for n in owner.body if isinstance(n, ast.FunctionDef) and n.name == name)
    return ast.get_source_segment(source, node)


def native_forward():
    return method(pinned(MODEL, MODEL_SHA), 'Gemma4TextModel')


def grouped_forward(source, *, enabled=False):
    if source != native_forward():
        raise ValueError('Only exact installed Gemma4TextModel.forward accepted')
    if enabled is False:
        return source
    if enabled is not True:
        raise ValueError('Explicit boolean source enablement required')
    # Preserve the exact native decoder call, including UserDict, positions,
    # per-kind masks/RoPE, KV state and all kwargs. Only nest its existing loop.
    start = source.index('        # decoder layers\n')
    stop = source.index('        hidden_states = self.norm(hidden_states)', start)
    original = source[start:stop]
    loop = original[original.index('        for i, decoder_layer'):].rstrip()
    header = '        for i, decoder_layer in enumerate(self.layers[: self.config.num_hidden_layers]):'
    if loop.count(header) != 1:
        raise ValueError('Exact native decoder loop')
    body = loop.replace(header, '        for i in range(start, start + 4):\n            decoder_layer = self.layers[i]', 1)
    body = '\n'.join('    ' + line if line else '' for line in body.splitlines())
    replacement = '''        # Held group4 source: current raw owner must be redesigned before use.
        if (not self.training or use_cache or past_key_values is not None
                or self.config.num_hidden_layers != 60
                or self.config.num_kv_shared_layers != 0
                or self.hidden_size_per_layer_input != 0
                or not all(layer.gradient_checkpointing for layer in self.layers)):
            raise ValueError("Exact native60 training/no-cache/no-PLE/no-cross-layer-KV contract")

        def run_group(hidden_states, start):
''' + body + '''
            return hidden_states

        for start in range(0, self.config.num_hidden_layers, 4):
            hidden_states = _sft32k_checkpoint(run_group, hidden_states, start,
                use_reentrant=False, early_stop=False)

'''
    changed = source[:start] + replacement + source[stop:]
    if changed.replace(replacement, original, 1) != source:
        raise ValueError('Whole native forward inverse')
    ast.parse(changed)
    return changed


def restored_mlp_forward():
    # This is the exact original nested checkpoint body, not a new arithmetic
    # implementation. The current bypass/cache installers must not overwrite it.
    return method(pinned(MLP, MLP_SHA), 'RecomputedMLP')


def current_owner_first_blocker(owner):
    """Read-only preflight; source proposal may not be installed on this owner."""
    if owner.phase != 'backward' or owner.visit_index != 0:
        raise ValueError('Inspect immediately after the genuine backward phase transition')
    expected = owner.phase_order[0]
    return dict(eligible=False, group4_first_outer_recompute_layer=56,
        current_owner_first_backward_layer=expected,
        reason='Group56..59 must reconstruct inner checkpoint inputs before layer59 VJP; current monotonic raw owner rejects56',
        FSDP_runtime_verified=False, raw_protocol_replacement_required=True)


if __name__ == '__main__':
    print('{"default_off":true,"GPU_calls":0,"live_installer":false,"runtime_eligible":false}')
