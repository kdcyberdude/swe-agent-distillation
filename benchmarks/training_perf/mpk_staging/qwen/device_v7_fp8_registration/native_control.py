"""Original vLLM Triton FP8 reference, called only inside an admitted GPU screen."""
from bind_graph import check

def native_control(torch,a,w,sa,sw,out,native_mm):
    check(torch,a,w,sa,sw,out)
    # Native block-size N remains128 even though this output tile has64 rows.
    # No quantizer, scales conversion, dense weight substitute or generic FP8 API.
    return native_mm(a,w,sa,sw,[128,128],torch.bfloat16)
