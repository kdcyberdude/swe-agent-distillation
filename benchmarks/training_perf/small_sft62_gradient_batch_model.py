"""Qualified all-six RMS/R12288 math with batched validation host transfers."""
from types import SimpleNamespace

import small_sft62_all_rms_model as original
import small_sft_compressed_mlp_scratch_model_run as parent
from small_sft62_sustained_worker import replace_exact


def rewrite(source):
    return replace_exact(parent.rewrite(source),[
        ('    import small_sft_norm_rope as norm_rope\n',
         '    import small_sft_norm_rope as norm_rope\n    import small_sft62_gradient_batch as gradient_batch\n'),
        ('    source = path.read_text()\n',
         '    source = path.read_text()\n    source = gradient_batch.runner_source(source)\n'),
        ('_configure_cache=configure))',
         '_configure_cache=configure, _configure_gradient_validation=gradient_batch.install_runner))')])


def source():
    return replace_exact(original.source(),[
        ('import small_sft_compressed_mlp_scratch_model_run as parent',
         '# Validation-transfer parent supplied by this wrapper.')])


if __name__ == '__main__':
    exec(compile(source(),__file__+':model','exec'),
         {**globals(),'parent':SimpleNamespace(rewrite=rewrite)})
