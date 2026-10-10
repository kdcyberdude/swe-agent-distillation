"""Default-off reverse prefetch; original two allocations and raw-byte math."""
import ast
import hashlib
from pathlib import Path

OLD = Path(__file__).with_name("sft31-current-P2P-two-buffer-prefetch-resume-20261010-candidate-v1.py")
OLD_SHA = "b43376e14da8f2667c43c8233ea9fc65cc5190028a80c428873711b9309ca2ad"
_source = OLD.read_text()
if hashlib.sha256(_source.encode()).hexdigest() != OLD_SHA:
    raise ValueError("Exact frozen two-buffer owner required")
_seams = [
    ('"""Default-off forward-only two-buffer owner; framework supplied by admitted caller.\n\nNo weight math changes. Backward gathers remain synchronous. Failed mandatory\njoins retain the owner, buffers, inputs, Work and native cache until process exit.\n"""',
     '"""Default-off forward/backward two-buffer owner; framework supplied by caller.\n\nNo weight math changes. Failed mandatory joins retain owner, buffers, inputs,\nWork and native cache until process exit. Binding joins the first BW boundary.\n"""'),
    ('if self.phase != "forward" or self.visit_index == 60:',
     'if self.visit_index == 60:'),
    ('"cap_bytes_per_rank": CAP, "forward_only": True, "performance_qualified": False}',
     '"cap_bytes_per_rank": CAP, "forward_only": False, "backward_prefetch": True, "performance_qualified": False}')]
_rendered = _source
for _before, _after in _seams:
    assert _rendered.count(_before) == 1 and _after not in _rendered
    _rendered = _rendered.replace(_before, _after, 1)
_inverse = _rendered
for _before, _after in reversed(_seams):
    assert _inverse.count(_after) == 1
    _inverse = _inverse.replace(_after, _before, 1)
assert _inverse == _source
ast.parse(_rendered)
exec(compile(_rendered, str(Path(__file__).resolve()) + ":exact_owner_inverse", "exec"), globals())
