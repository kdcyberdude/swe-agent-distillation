"""Original numerical/speed gates with the admitted16warp/32key resource tradeoff."""
import small_sft62_headsplit_w16n32_probe as original
from small_sft62_sustained_worker import replace_exact


def source():
    return replace_exact(original.source(), [
        ("resources['spills'] or resources['shared_bytes'] > 101376",
         "resources['registers'] > 128 or resources['shared_bytes'] > 101376"),
        ('Reject spilling or oversized native layout before timing',
         'Reject resources exceeding the admitted16warp control-relative budget'),
        ('Original successful no-spill offline resource gate required',
         'Successful control-relative resource proof and exact admitted CUBIN required')])


if __name__ == '__main__':
    exec(compile(source(),__file__+':probe','exec'),globals())
