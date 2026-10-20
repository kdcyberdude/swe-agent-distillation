"""Same actual global34 FP64 oracle, now for register-resident Q on SM89."""
import small_sft62_fullqk_probe as original
from small_sft62_sustained_worker import replace_exact


def source():
    return replace_exact(original.source(), [
        ('from small_sft62_fullqk_forward import forward as full_forward',
         'from small_sft62_resident_q_forward import forward as full_forward'),
        ("choices=('q32-k32-d512','q32-k64-d256')", "choices=('q64-resident','q32-resident')"),
        ('only M/N/R contraction layout changes', 'only invariant query-load placement/static unrolling and optional query-tile size change')])


if __name__ == '__main__':
    exec(compile(source(), __file__+':probe', 'exec'), globals())
