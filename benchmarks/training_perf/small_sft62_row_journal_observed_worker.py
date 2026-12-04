"""Original all-six RMS full observer with synchronous native-row journal."""
from pathlib import Path

import small_sft62_residual_observed_worker as original
from small_sft62_sustained_worker import replace_exact


def _journal_source(source):
    return replace_exact(source,[
        ('    import small_sft_norm_rope as norm_rope\n',
         '    import small_sft_norm_rope as norm_rope\n    import small_sft62_row_journal as row_journal\n'),
        ('    source = _install_sustained(source)\n',
         '    source = _install_sustained(source)\n    source = row_journal.runner_source(source)\n'),
        ('_configure_sustained=_configure_sustained))',
         '_configure_sustained=_configure_sustained, _configure_row_journal=row_journal.install_runner))')])


text=Path(original.__file__).read_text()
if text.count('small_sft_residual_rms_binding')!=2:raise ValueError('Original all-six RMS imports required')
text=text.replace('small_sft_residual_rms_binding','small_sft62_all_rms_binding')
text=replace_exact(text,[
    ('    return parent.replace_exact(_original_source(source), [\n',
     '    return parent.replace_exact(_journal_source(_original_source(source)), [\n')])
exec(compile(text,__file__+':observer','exec'),globals())
