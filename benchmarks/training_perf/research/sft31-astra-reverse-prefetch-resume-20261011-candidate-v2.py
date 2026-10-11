"""Current source patch plus explicit first-backward drain accounting."""
import hashlib
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
_path = HERE / 'sft31-astra-reverse-prefetch-resume-20261011-candidate-v1.py'
_raw = _path.read_bytes()
_spec = importlib.util.spec_from_file_location('held_reverse_v1', _path)
prior = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(prior)
source_definition = prior.source_definition


def render_build_binding(source, *, enabled=False):
    rendered = prior.render_build_binding(source, enabled=enabled)
    if not enabled:
        return rendered
    before = '                self.drain_FSDP()\n            return super().enter(layer)'
    after = '''                self.reverse_first_backward_started = getattr(self, 'reverse_first_backward_started', 0) + 1
                self.drain_FSDP()
                self.reverse_first_backward_returned = getattr(self, 'reverse_first_backward_returned', 0) + 1
            return super().enter(layer)
        def close(self, completed):
            result = super().close(completed)
            result['reverse_first_backward_started'] = getattr(self, 'reverse_first_backward_started', 0)
            result['reverse_first_backward_returned'] = getattr(self, 'reverse_first_backward_returned', 0)
            return result'''
    if rendered.count(before) != 1:
        raise ValueError('Exact reviewed first-backward boundary seam')
    changed = rendered.replace(before, after, 1)
    if changed.replace(after, before, 1) != rendered:
        raise ValueError('Whole drain-counter inverse')
    return changed
