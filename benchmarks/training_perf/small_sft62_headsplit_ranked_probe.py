"""Actual-input screen for the admitted typed batch2 head-split kernel."""
import small_sft62_headsplit_return_probe as original
from small_sft62_sustained_worker import replace_exact


def source():
    return replace_exact(original.source(), [
        ('from small_sft62_headsplit_return import forward as implementation',
         'from small_sft62_headsplit_ranked import forward as implementation')])


if __name__ == '__main__':
    exec(compile(source(),__file__+':probe','exec'),globals())
