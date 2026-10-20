"""Original actual-input FP64/full-T speed screen for the32-key alternative."""
import small_sft62_headsplit_ranked_probe as original
from small_sft62_sustained_worker import replace_exact


def source():
    return replace_exact(original.source(), [
        ('from small_sft62_headsplit_ranked import forward as implementation',
         'from small_sft62_headsplit_w16n32 import forward as implementation'),
        ("choices=('G2-M64-N64',)","choices=('G2-M64-N32',)"),
        ('two D256 warp groups, Q128register/128shared, eight joint PV fragments; full D512 work retained',
         'two D256 groups,16warps,64query/32key tile,all Q in64KiB shared,eight joint PV fragments; full D512 work retained')])


if __name__ == '__main__':
    exec(compile(source(),__file__+':probe','exec'),globals())
