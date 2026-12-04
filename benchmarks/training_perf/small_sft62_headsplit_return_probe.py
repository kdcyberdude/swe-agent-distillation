"""Actual full-T oracle for the resource-gated explicit shared-branch kernel."""
import small_sft62_headsplit_probe as original
from small_sft62_sustained_worker import replace_exact


def source():
    return replace_exact(original.source(), [
        ('from small_sft62_headsplit_forward import forward as implementation',
         'from small_sft62_headsplit_return import forward as implementation')])


if __name__ == '__main__':
    exec(compile(source(),__file__+':probe','exec'),globals())
