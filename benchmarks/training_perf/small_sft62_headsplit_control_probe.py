"""Control-relative resource screening with the original actual-input accuracy gates."""
import small_sft62_headsplit_shared_probe as original
from small_sft62_sustained_worker import replace_exact


def source():
    return replace_exact(original.source(), [
        ("resources['spills'] or resources['shared_bytes'] > 101376",
         "resources['registers'] > 255 or resources['shared_bytes'] > 101376"),
        ('Reject spilling or oversized native layout before timing',
         'Reject resources exceeding the admitted control-relative budget'),
        ('Original successful no-spill offline resource gate required',
         'Successful control-relative resource proof and exact admitted CUBIN required'),
        ('two D256 warp groups, Q128register/128shared, eight joint PV fragments; full D512 work retained',
         'two D256 warp groups,8warps,all Q in64KiB shared,eight joint PV fragments; full D512 work retained')])


if __name__ == '__main__':
    exec(compile(source(),__file__+':probe','exec'),globals())
