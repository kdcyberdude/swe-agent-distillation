"""Run all original adversarial closure checks against the full-value candidate."""
from pathlib import Path

source = Path(__file__).with_name('test_inference_adk_qat_global_vo_closure.py').read_text()
changes = [('inference_adk_qat_global_vo_closure','inference_adk_qat_global_k16_closure'),
           ('VO256','K16')]
modified = source
for old,new in changes:
    assert old in modified
    modified = modified.replace(old,new)
inverse = modified
for old,new in reversed(changes): inverse = inverse.replace(new,old)
assert inverse == source
exec(compile(modified,'<original-seven-closure-checks-K16>','exec'),globals())
