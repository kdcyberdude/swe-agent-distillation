"""Default-off training-interpreter Triton3.7.1 binding; frozen V1 runner inverse."""
from pathlib import Path as _SourcePath
import hashlib as _source_hashlib
import importlib.util as _source_importlib
_SOURCE = _SourcePath(__file__).resolve().parent / 'sft31-current-attention-centered-BF16-fused-dS-pack-resume-20261010-operation-global-worker-v1.py'
_SOURCE_SHA = 'eabb7ed66e159edf71ec9ca0344f04b54233f9cedf9446882d0a6b1b95a01456'
_SOURCE_SEAMS = [('sft31-current-attention-centered-BF16-fused-dS-pack-resume-20261010-candidate-v1.py', 'sft31-current-attention-centered-BF16-fused-dS-pack-resume-20261010-candidate-v2.py'), ('6e521d95024a78b5b8ad79923c0ea2ca72cc0652d1991a7b661afe8d6a63e57b', '92994a25aa8ac27d265cce679c9f0e3ae92cf708c23c0e0503b84b72140bd4be'), ('sft31-current-attention-centered-BF16-fused-dS-pack-resume-20261010-operation-runtime-v1.py', 'sft31-current-attention-centered-BF16-fused-dS-pack-resume-20261010-operation-runtime-v2.py'), ('d2c8154b37081847a71cb0ada41f944a940d9e60d716e5b5b7a343ab42d3eac2', 'f102f3f4664baccbabe1a972bba8fa21bb60f43e141ad5785e0450fcb8f8ba8a'), ('admitted-runner-gpu{card}-v1.json', 'admitted-runner-gpu{card}-v2.json'), ('prepare-runner-gpu{card}-v1.json', 'prepare-runner-gpu{card}-v2.json')]
if _source_hashlib.sha256(_SOURCE.read_bytes()).hexdigest() != _SOURCE_SHA:
    raise ValueError("Frozen fused V1 operation source pin")
_spec = _source_importlib.spec_from_file_location("private_frozen_fused_v1_global", _SOURCE)
_ancestor = _source_importlib.module_from_spec(_spec); _spec.loader.exec_module(_ancestor)
_payload = _ancestor._rendered
_rendered = _payload
for _before, _after in _SOURCE_SEAMS:
    if _rendered.count(_before) != 1: raise ValueError("One exact V2 binding seam")
    _rendered = _rendered.replace(_before, _after, 1)
_inverse = _rendered
for _before, _after in reversed(_SOURCE_SEAMS):
    if _inverse.count(_after) != 1: raise ValueError("One exact V2 binding inverse")
    _inverse = _inverse.replace(_after, _before, 1)
if _inverse != _payload: raise ValueError("Whole frozen fused V1 runner inverse")
exec(compile(_rendered, str(__file__)+":training_interpreter_v2", "exec"), globals())
