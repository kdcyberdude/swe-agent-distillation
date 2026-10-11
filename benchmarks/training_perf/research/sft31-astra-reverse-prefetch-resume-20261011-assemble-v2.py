"""Thin create-only V2 adapter to the existing root capture-envelope assembler."""
import sys
if __name__ == '__main__' and '--run' not in sys.argv:
    print('{"default_off":true,"queue_GPU_calls":0}'); raise SystemExit
from pathlib import Path

_here = Path(__file__).resolve().parent
_old = 'sft31-current-first-local-attention-reference-resume-20261011-'
_new = 'sft31-astra-reverse-prefetch-resume-20261011-'
_path = _here / (_old + 'assemble-v1.py')
_scope = {'__name__': 'frozen_original_capture_assembly', '__file__': str(_path)}
exec(compile(_path.read_bytes(), str(_path), 'exec'), _scope)
_source = _scope['_compiled'].replace(_old, _new)
_edits = (
    ("PREP=HERE/(PREFIX+'preparation-v1.json')", "PREP=HERE/(PREFIX+'preparation-v2.json')"),
    ("PREFIX+'worker-v1.py'", "PREFIX+'worker-v2.py'"),
    ("PREFIX+'controller-v1.py'", "PREFIX+'controller-v2.py'"),
    ("PREFIX+'queue-manifest-'+args.arm+'-v1.json'", "PREFIX+'queue-manifest-'+args.arm+'-v2.json'"),
    ("PREFIX+'actual-admission-'+args.arm+'-v1.json'", "PREFIX+'actual-admission-'+args.arm+'-v2.json'"),
    ("arm in ('control','candidate')", "arm == 'candidate'"),
    ("    plan=deepcopy(earned)", "    plan=deepcopy(earned)\n    plan['budget']=worker.bounded_budget(earned['budget'])"),
    ("changed={'schema','job_label','source_sha256','numerical_capture'}",
     "changed={'schema','job_label','source_sha256','numerical_capture','budget'}"),
    ('Observe original example4 layer0/1 actual attention replay QKV/Y and same-saved-QKV gO/gQ/gK/gV through original warm/reset Adam1. ',
     'Check current-route reverse raw prefetch on original warm/reset/Adam1 with compact terminal finite metadata. '),
)
for _before, _after in _edits:
    if _source.count(_before) != 1:
        raise ValueError('Exact inherited root assembly seam: ' + _before)
    _source = _source.replace(_before, _after, 1)
exec(compile(_source, __file__ + ':root_assembly_identity_budget_only', 'exec'), globals())
