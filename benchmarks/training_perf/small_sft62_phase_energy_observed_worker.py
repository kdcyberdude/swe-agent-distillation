"""Original all-six RMS full observer; whole-update/continuous energy retained."""
from pathlib import Path

import small_sft62_residual_observed_worker as original
from small_sft62_sustained_worker import replace_exact


def _phase_source(source):
    return replace_exact(source,[
        ('    import small_sft_norm_rope as norm_rope\n',
         '    import small_sft_norm_rope as norm_rope\n    import small_sft62_phase_energy as phase_energy\n'),
        ('    source = path.read_text()\n',
         '    source = path.read_text()\n    source = phase_energy.runner_source(source)\n'),
        ('_configure_sustained=_configure_sustained))',
         '_configure_sustained=_configure_sustained, _configure_phase_energy=phase_energy.install_runner))')])


text=Path(original.__file__).read_text()
if text.count('small_sft_residual_rms_binding')!=2:raise ValueError('Original all-six RMS imports required')
text=text.replace('small_sft_residual_rms_binding','small_sft62_all_rms_binding')
text=replace_exact(text,[
    ('    return parent.replace_exact(_original_source(source), [\n',
     '    return parent.replace_exact(_phase_source(_original_source(source)), [\n')])
exec(compile(text,__file__+':observer','exec'),globals())
