"""Actual-input screen only after the all-shared-query resource gate passes."""
import small_sft62_headsplit_ranked_probe as original
from small_sft62_sustained_worker import replace_exact


def source():
    return replace_exact(original.source(), [
        ('from small_sft62_headsplit_ranked import forward as implementation',
         'from small_sft62_headsplit_shared import forward as implementation')])


if __name__ == '__main__':
    exec(compile(source(),__file__+':probe','exec'),globals())
