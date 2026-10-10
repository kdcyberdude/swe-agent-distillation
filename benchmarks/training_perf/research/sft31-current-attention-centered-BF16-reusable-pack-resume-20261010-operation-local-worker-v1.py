"""Default-off exact local reusable-pack successor of the frozen manual runner."""
from pathlib import Path as _SourcePath
import hashlib as _source_hashlib

_SOURCE = _SourcePath(__file__).resolve().parent / 'sft31-current-attention-centered-BF16-resume-20261010-worker-v1.py'
_SOURCE_SHA = 'd207df36779f6abd3adb16b059dcc1187bd47e210b7bd45f4c42bc2f18232a1b'
_SOURCE_SEAMS = [('PREFIX = "sft31-current-attention-centered-BF16-resume-20261010-"', 'PREFIX = "sft31-current-attention-centered-BF16-reusable-pack-resume-20261010-operation-local-"'), ('CANDIDATE = HERE / (PREFIX + "candidate-v1.py")', 'CANDIDATE = HERE / "sft31-current-attention-centered-BF16-reusable-pack-resume-20261010-candidate-v1.py"\nEXPECTED_PACK_LEDGER = {\'forward_pack_calls\': 64, \'backward_pack_calls\': 128, \'forward_packed_elements\': 177873664, \'backward_packed_elements\': 355747328}'), ('.create(_runtime_torch, enabled=True)', '.create(_runtime_torch, scope="local", enabled=True)'), ('_manual_ledger=core.ledger, _scope=None)', '_manual_ledger=core.ledger, _pack_ledger=core.pack_ledger, _scope=None)'), ('direct_manual_scope=True, inherited_SDPA_scope=False)', 'direct_manual_scope=True, inherited_SDPA_scope=False,\n            actual_pack_ledger=dict(self.backend._pack_ledger))'), ('and self.backend._manual_ledger == EXPECTED_LEDGER,', 'and self.backend._manual_ledger == EXPECTED_LEDGER\n                and self.backend._pack_ledger == EXPECTED_PACK_LEDGER,'), ('"EXPECTED_LEDGER": EXPECTED_LEDGER,', '"EXPECTED_LEDGER": EXPECTED_LEDGER, "EXPECTED_PACK_LEDGER": EXPECTED_PACK_LEDGER,'), ('                    entry[\'actual_manual_dtype_ledger\'] = dict(backend._manual_ledger)", 1),', '                    entry[\'actual_manual_dtype_ledger\'] = dict(backend._manual_ledger)\\n"\n     "                    require(backend._pack_ledger == EXPECTED_PACK_LEDGER, \'Actual grouped reusable-pack lifetime/call geometry\')\\n"\n     "                    entry[\'actual_pack_ledger\'] = dict(backend._pack_ledger)", 1),'), ('require(sha(CANDIDATE) == "f72d4a29b4ef44c242e489b480a03e33b41d4a035b2fefe1b4fa296426f29e7a"', 'require(sha(CANDIDATE) == "77ac20a076dc9aa89526c0e2544806a62f71181fbe8c2ce00d75b50fcb9638a9"'), ('ACTUAL_LOCAL_CENTERED_BF16_MANUAL_OPERATION_SCREEN_COMPLETE_ALL_QUALIFICATION_HELD', 'ACTUAL_LOCAL_CENTERED_BF16_REUSABLE_PACK_MANUAL_OPERATION_SCREEN_COMPLETE_ALL_QUALIFICATION_HELD'), ("implementation='manual_centered_BF16_mm'", "implementation='manual_centered_BF16_reusable_pack_mm'"), ("output / 'centered-BF16-manual-screen.json'", "output / 'centered-BF16-reusable-pack-manual-screen.json'")]
_payload = _SOURCE.read_bytes()
if _source_hashlib.sha256(_payload).hexdigest() != _SOURCE_SHA:
    raise ValueError("Frozen manual-runner ancestor")
_rendered = _payload.decode()
for _before, _after in _SOURCE_SEAMS:
    if _rendered.count(_before) != 1:
        raise ValueError("One exact reusable-pack runner seam")
    _rendered = _rendered.replace(_before, _after, 1)
_inverse = _rendered
for _before, _after in reversed(_SOURCE_SEAMS):
    if _inverse.count(_after) != 1:
        raise ValueError("One exact reusable-pack runner inverse")
    _inverse = _inverse.replace(_after, _before, 1)
if _inverse != _payload.decode():
    raise ValueError("Whole manual-runner inverse")
# Real shared module globals bind Scope, factory and compiled-controller callbacks.
exec(compile(_rendered, str(_SourcePath(__file__)) + ":owned_reusable_pack_runner", "exec"), globals())
