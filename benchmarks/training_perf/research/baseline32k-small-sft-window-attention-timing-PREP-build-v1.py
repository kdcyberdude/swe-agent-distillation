"""Held source/closed-evidence timing plan; no tensor payload or CUDA reads."""
import copy
from pathlib import Path
import sys

worker=__import__('baseline32k-small-sft-window-attention-timing-worker-v1')


def build():
    value=copy.deepcopy(worker.read(worker.old.PREP));worker.screen.earned()
    value.update(schema='baseline32k_small_native_window_timing_PREP_v1',
        job_label='baseline32k-small-SFT-native-window8166-timing-AD102-v1',policy=worker.screen.POLICY,
        earned_native_agreement=worker.screen.EVIDENCE,same_payload_sha256=worker.screen.PAYLOAD_SHA,
        absolute_FP32_qualification_held=True,reference_rerun=False,
        decision='Measure up to3 matching native/window FW+VJP timing pairs after earned same-input native agreement. Preserve shared absoluteFP32 failures; no32K/MFU/quality promotion.',
        current32K_next='Only if faster and stable: new owned local registry binding in original32K reset warmup+one-update pilot, with actual local QKV/incoming capture and first-step state diagnostics. Do not rerun current32K baseline merely for a dashboard. Matching32K performance, ten600s windows and quality remain separate.')
    for name in ('operation','worker','controller','root','PREP-build','CPUproof'):
        p=worker.HERE/(worker.PREFIX+name+'-v1.py');value['source_sha256'][str(p)]=worker.sha(p)
    value['source_sha256'].update(worker.screen.EVIDENCE)
    for module in list(sys.modules.values()):
        if getattr(module,'__file__',None):
            p=Path(module.__file__).resolve()
            if p.is_relative_to(worker.HERE) and p.suffix=='.py':value['source_sha256'][str(p)]=worker.sha(p)
    return value
