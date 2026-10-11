"""Held source-only patch of the current ReadyV4 continuous binding builder.

No imports of the route/framework, no admission, and no worker entry point.
Root must install the returned definition in its private Ready factory namespace
before the existing placement/cache composition builds that factory's route.
"""
import ast
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE / 'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-worker-v1.py'
BASE_SHA = '61606fff7da6303c01a3448e23070dd7844d39f29f61f8c9dc56d4c405d06a6a'
OWNER_SEAMS = (
    ('if self.phase != "forward" or self.visit_index == 60:',
     'if self.visit_index == 60:'),
    ('"cap_bytes_per_rank": CAP, "forward_only": True, "performance_qualified": False}',
     '"cap_bytes_per_rank": CAP, "forward_only": False, "backward_prefetch": True, "performance_qualified": False}'),
)


def source_definition():
    raw = BASE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != BASE_SHA:
        raise ValueError('Current continuous owner builder source changed')
    source = raw.decode()
    node = next(n for n in ast.parse(source).body
                if isinstance(n, ast.FunctionDef) and n.name == 'build_binding')
    return ast.get_source_segment(source, node)


def render_build_binding(source, *, enabled=False):
    """Only an exact current builder can be transformed; default is identity."""
    if source != source_definition():
        raise ValueError('Exact current ReadyV4 build_binding definition required')
    if enabled is False:
        return source
    if enabled is not True:
        raise ValueError('Explicit boolean enable required')
    anchor = "    owner = compile_module(owner_source, OWNER, 'private_continuous_P2_owner', {'_sustained_runtime': runtime})"
    extra = '    owner_source = seams.change(owner_source, ' + repr(OWNER_SEAMS) + ')\n'
    protocol_anchor = "    actual = binding.make_scope_module.__globals__\n"
    protocol_extra = '''    class ReverseLayerProtocol(binding.LayerProtocol):
        def enter(self, layer):
            # raw59 is reused; inherited new_gather=False would skip this join.
            if self.current_phase == "backward" and self.owner.visit_index == 0:
                self.drain_FSDP()
            return super().enter(layer)
    actual['LayerProtocol'] = ReverseLayerProtocol
'''
    edits = ((anchor, extra + anchor),
             (protocol_anchor, protocol_anchor + protocol_extra))
    rendered = source
    for before, after in edits:
        if rendered.count(before) != 1:
            raise ValueError('Current builder seam changed')
        rendered = rendered.replace(before, after, 1)
    inverse = rendered
    for before, after in reversed(edits):
        inverse = inverse.replace(after, before, 1)
    if inverse != source:
        raise ValueError('Whole current builder inverse failed')
    ast.parse(rendered)
    return rendered
