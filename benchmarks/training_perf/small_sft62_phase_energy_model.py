"""Original all-six RMS/R12288 model; whole-update and continuous energy retained."""
from types import SimpleNamespace

import small_sft62_all_rms_model as original
import small_sft_compressed_mlp_scratch_model_run as parent
from small_sft62_sustained_worker import replace_exact


def rewrite(source):
    return replace_exact(parent.rewrite(source),[
        ('    import small_sft_norm_rope as norm_rope\n',
         '    import small_sft_norm_rope as norm_rope\n    import small_sft62_phase_energy as phase_energy\n'),
        ('    source = path.read_text()\n',
         '    source = path.read_text()\n    source = phase_energy.runner_source(source)\n'),
        ('_configure_cache=configure))',
         '_configure_cache=configure, _configure_phase_energy=phase_energy.install_runner))')])


def source():
    return replace_exact(original.source(),[
        ('import small_sft_compressed_mlp_scratch_model_run as parent',
         '# Phase telemetry parent supplied by this wrapper.')])


if __name__=='__main__':
    exec(compile(source(),__file__+':model','exec'),{**globals(),'parent':SimpleNamespace(rewrite=rewrite)})
