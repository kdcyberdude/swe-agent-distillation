"""One original all-six RMS/R12288 trajectory with balanced diagnostic hash blocks."""
from types import SimpleNamespace

import small_sft62_gradient_batch_model as original
from small_sft62_sustained_worker import replace_exact


def rewrite(source):
    return replace_exact(original.rewrite(source),[
        ('import small_sft62_gradient_batch as gradient_batch',
         'import small_sft62_gradient_abba as gradient_batch')])


if __name__=='__main__':
    exec(compile(original.source(),__file__+':model','exec'),
         {**globals(),'parent':SimpleNamespace(rewrite=rewrite)})
