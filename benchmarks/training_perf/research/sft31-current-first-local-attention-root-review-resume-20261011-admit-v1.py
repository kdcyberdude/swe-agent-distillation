"""Root-only inherited review/arm admission; no execution without explicit action."""
import hashlib
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_OLD = _HERE / 'sft31-first-local-envelope-recovery-root-resume-20261011-admit-v1.py'
_raw = _OLD.read_bytes()
if hashlib.sha256(_raw).hexdigest() != '2897291bd007d9657afecb14f23dc8da77aac79c1ccfd8500295aa5e87ab013b':
    raise ValueError('Exact successful frozen root helper')
_original = _raw.decode()
_changes = (
    ("P = 'sft31-first-local-envelope-recovery-root-resume-20261011-'",
     "P = 'sft31-current-first-local-attention-root-review-resume-20261011-'"),
    ("Q = 'sft31-first-local-envelope-recovery-resume-20261011-'",
     "Q = 'sft31-current-first-local-attention-reference-resume-20261011-'"),
    ("PREP_SHA = 'f6ec93b1f4d3ca936651ea517f61b741b15802894002194cbd165eb6f520d883'",
     "PREP_SHA = 'db8747ba3d155684c65cac203f2d6c76e68c81d1a8c3f401dde4fe7b1861589c'"),
    ("old_path = H / 'sft31-first-local-root-resume-20261011-review-v1.json'",
     "old_path = H / 'sft31-first-local-envelope-recovery-root-resume-20261011-review-v1.json'"),
    ("len(prep['source_sha256']) == 712", "len(prep['source_sha256']) == 723"),
    ("        source_count=712, source_bytes=total, source_preparation=",
     "        source_count=723, source_bytes=total, source_preparation="),
    ("dict(source_review_passed=True, source_count=712, source_bytes=total)",
     "dict(source_review_passed=True, source_count=723, source_bytes=total)"),
    ("assert all(m._alias_inverse == m._original_alias for m in (worker, assembly, observer))",
     "assert observer.MAX_CLONE_BYTES == 319881216 and observer.COMPONENTS == ('Q','K','V','Y','gO','gQ','gK','gV')"),
    ("worker.COST['observer_clone_bytes_per_arm'] == 279289856",
     "worker.COST['observer_clone_bytes_per_arm'] == 319881216"),
    ("Recovery passes the actual outer plan into Capture and explicitly joins candidate placement witness to original example4 corpus repo; native40 components and arithmetic/checkpoint body inverse preserved. Backward replay excluded, incoming gradient returned unchanged, clones retired after Adam/barrier/device sync and successful export.",
     "The inherited endpoint passes the actual outer plan into Capture. Actual initialized Centered/Owner/core callbacks retain Adam1 replay QKV/Y and the same saved-QKV incoming gO and returned gQ/gK/gV for example4, layers0/1. All tensor arithmetic/checkpoint statements remain exact; clones retire after Adam/barrier/device sync and successful export. Candidate capture first, control conditional; FP32 operation and all qualification remain separately held."),
    ("Locate the first original forward or immediate VJP divergence for example4 before independent represented-input contraction references",
     "Capture selected current example4 attention replay and saved-QKV VJP operands before same-input GF/native/FP32 diagnostics"),
    ("Existing retained gradients identify crossarchitecture differences but omit the incoming operands and earliest local forward divergence",
     "Existing first-local captures do not expose selected attention QKV, its incoming gO or returned three-input VJP on a common saved forward"),
)
_compiled = _original
_locations = []
for _before, _after in _changes:
    if _compiled.count(_before) != 1:
        raise ValueError('One inherited root helper seam: ' + _before[:70])
    _index = _compiled.index(_before)
    _locations.append((_index, _before, _after))
    _compiled = _compiled[:_index] + _after + _compiled[_index + len(_before):]
_inverse = _compiled
for _index, _before, _after in reversed(_locations):
    if _inverse[_index:_index + len(_after)] != _after:
        raise ValueError('Exact helper inverse location')
    _inverse = _inverse[:_index] + _before + _inverse[_index + len(_after):]
if _inverse != _original:
    raise ValueError('Whole successful root helper inverse')
exec(compile(_compiled, __file__ + ':attention_identity_contract_only', 'exec'), globals())
