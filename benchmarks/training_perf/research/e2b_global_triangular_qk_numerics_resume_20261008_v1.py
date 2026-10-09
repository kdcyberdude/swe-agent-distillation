"""Original strict coordinate/row budgets on the active causal QK domain."""
import ast
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
ORIGINAL = HERE/'e2b_query_tiled_attention_readout_resume_20261008.py'


def require(ok, message):
    if not ok: raise ValueError(message)


def source():
    raw = ORIGINAL.read_text()
    node = next(n for n in ast.parse(raw).body if isinstance(n, ast.FunctionDef) and n.name == 'summarize')
    before = ast.get_source_segment(raw, node)
    patches = [
        ('squares=floor_squares=0.;maxerror=', 'squares=floor_squares=0.;active_denominator=0.;maxerror='),
        ("        m=metric(r,actual,b,rms);", "        active=np.arange(dim)[None,:]<=np.arange(begin,begin+len(r))[:,None]\n        r=np.where(active,r,0.);actual=np.where(active,actual,0.);b=np.where(active,b,np.uint16(0))\n        active_denominator+=float(np.sum(r*r))\n        m=metric(r,actual,b,rms);"),
        ('hist+=np.histogram(ratios,bins)[0]', 'hist+=np.histogram(ratios[active],bins)[0]'),
        ("        selected=np.argpartition(m['delta'].ravel(),-min(16,m['delta'].size))[-min(16,m['delta'].size):]",
         "        eligible=np.flatnonzero(active.ravel());count=min(16,len(eligible))\n        selected=eligible[np.argpartition(m['delta'].ravel()[eligible],-count)[-count:]]"),
        ('denominator=float(np.sum(ref*ref))', 'denominator=active_denominator'),
        ("'elements':ref.size", "'elements':dim*(dim+1)//2"),
    ]
    after = before
    for old, new in patches:
        require(after.count(old) == 1, 'Unique original active-domain metric seam')
        after = after.replace(old, new)
    recovered = after
    for old, new in reversed(patches): recovered = recovered.replace(new, old)
    require(recovered == before, 'Original rounding/strict budget source inverse differs')
    return before, after, patches


def summarize(reference, bits):
    import numpy as np
    require(reference.ndim == 2 and reference.shape[0] == reference.shape[1] and reference.shape == bits.shape,
            'Complete same-input square reference and BF16 output required')
    namespace = {**globals(), 'np': np}
    exec(compile(source()[1], str(ORIGINAL)+':original-strict-active-QK-domain', 'exec'), namespace)
    result = namespace['summarize'](reference, bits)
    result['numerical_domain'] = 'All lower-triangle and diagonal coordinates; original full raw-QK reference RMS. Future coordinates are omitted by the separately qualified finite-mask domain contract.'
    result['row_relative_RMSE_domain'] = 'Active-domain error norm/reference norm; zero padding both arrays does not change this ratio.'
    return result
