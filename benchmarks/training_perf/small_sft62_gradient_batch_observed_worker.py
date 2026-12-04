"""Original all-six RMS observer with the same batched validation path as the model."""
from pathlib import Path

import small_sft62_residual_observed_worker as original
from small_sft62_sustained_worker import replace_exact


def _gradient_source(source):
    # The sustained recipe already supplies its own runner configuration.
    return replace_exact(source,[
        ('    import small_sft_norm_rope as norm_rope\n',
         '    import small_sft_norm_rope as norm_rope\n    import small_sft62_gradient_batch as gradient_batch\n'),
        ('    source = path.read_text()\n',
         '    source = path.read_text()\n    source = gradient_batch.runner_source(source)\n'),
        ('_configure_sustained=_configure_sustained))',
         '_configure_sustained=_configure_sustained, _configure_gradient_validation=gradient_batch.install_runner))')])


text = Path(original.__file__).read_text()
if text.count('small_sft_residual_rms_binding')!=2:
    raise ValueError('Original all-device RMS import seams required')
text = text.replace('small_sft_residual_rms_binding','small_sft62_all_rms_binding')
text = replace_exact(text,[
    ('    return parent.replace_exact(_original_source(source), [\n',
     '    return parent.replace_exact(_gradient_source(_original_source(source)), [\n')])
exec(compile(text,__file__+':observer','exec'),globals())
