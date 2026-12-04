"""Original RAM-only producer with all-six RMS and optional phase telemetry omitted."""
from pathlib import Path

import small_sft62_residual_aux_worker as original
from small_sft62_sustained_worker import replace_exact

text=replace_exact(Path(original.__file__).read_text(),[
    ('small_sft62_residual_observed_worker','small_sft62_phase_energy_observed_worker'),
    ('small_sft_residual_rms_binding','small_sft62_all_rms_binding')])
exec(compile(text,__file__+':auxiliary','exec'),globals())
