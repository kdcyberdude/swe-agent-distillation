"""Held Adam1 attention capture: existing physical entry and native gates retained."""
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREFIX = 'sft31-current-first-local-attention-reference-resume-20261011-'
OLD = 'sft31-first-local-envelope-recovery-resume-20261011-'
_provider = HERE / (OLD + 'worker-v1.py')
_raw = _provider.read_bytes()
if hashlib.sha256(_raw).hexdigest() != '5fa5876cfe1ec13686d27d54a761b2051d6d5ae753870e671812b2c4376f0eb3':
    raise ValueError('Exact frozen working first-local entry provider')
_scope = {'__name__': 'frozen_attention_capture_entry', '__file__': str(_provider)}
exec(compile(_raw, str(_provider), 'exec'), _scope)
_original = _scope['_source']
_changes = ((OLD, PREFIX), ('observer_clone_bytes_per_arm=279289856', 'observer_clone_bytes_per_arm=319881216'))
_compiled = _original
for _before, _after in _changes:
    if _compiled.count(_before) < 1 or _after in _compiled:
        raise ValueError('Exact identity/clone cap source seam')
    _compiled = _compiled.replace(_before, _after)
_inverse = _compiled
for _before, _after in reversed(_changes):
    _inverse = _inverse.replace(_after, _before)
if _inverse != _original:
    raise ValueError('Whole inherited worker inverse')
exec(compile(_compiled, __file__ + ':identity_and_clone_cap_only', 'exec'), globals())
_terminal_tensor_source = capture_tensor_source


def capture_tensor_source(source):
    observer = load(HERE / (PREFIX + 'observer-v1.py'), 'actual_attention_capture_phases')
    return observer.phase_source(_terminal_tensor_source(source))


if __name__ == '__main__':
    main()
