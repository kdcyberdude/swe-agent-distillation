"""Original actual-input numerical and speed screen for the16warp kernel."""
import small_sft62_headsplit_ranked_probe as original
from small_sft62_sustained_worker import replace_exact


def source():
    return replace_exact(original.source(), [
        ('from small_sft62_headsplit_ranked import forward as implementation',
         'from small_sft62_headsplit_w16 import forward as implementation')])


if __name__ == '__main__':
    exec(compile(source(),__file__+':probe','exec'),globals())
