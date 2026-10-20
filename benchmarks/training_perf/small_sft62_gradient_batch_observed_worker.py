"""Original all-six RMS observer with the same batched validation path as the model."""
from pathlib import Path
from types import FunctionType,SimpleNamespace

import small_sft62_residual_observed_worker as original
import small_sft62_gradient_batch_model as model
from small_sft62_sustained_worker import replace_exact

_gradient_source = FunctionType(model.rewrite.__code__,
    {**model.rewrite.__globals__,'parent':SimpleNamespace(rewrite=lambda source:source)})
text = Path(original.__file__).read_text()
if text.count('small_sft_residual_rms_binding')!=2:
    raise ValueError('Original all-device RMS import seams required')
text = text.replace('small_sft_residual_rms_binding','small_sft62_all_rms_binding')
text = replace_exact(text,[
    ('    return parent.replace_exact(_original_source(source), [\n',
     '    return parent.replace_exact(_gradient_source(_original_source(source)), [\n')])
exec(compile(text,__file__+':observer','exec'),globals())
