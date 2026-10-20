"""Derive a separate one-draft scheduler without changing the existing2/4 guards."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[6]
BASE=Path(__file__).resolve().parents[2]
PREP=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'benchmarks/training_perf'))


if __name__=='__main__':
    utility=BASE/'preparation/prepare_native_MTP2_current_v502_cache.py'
    spec=importlib.util.spec_from_file_location('one_draft_source_derivation',utility)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    source=ROOT/'benchmarks/training_perf/inference_adk_qat_mtp_scheduler.py'
    target=ROOT/'benchmarks/training_perf/inference_adk_qat_mtp1_scheduler.py'
    replacements=[('native MTP2/4 V2 ledgers','native MTP1 V2 ledgers'),
        ('draft_tokens=2','draft_tokens=1'),('draft_tokens not in (2, 4)','draft_tokens != 1'),
        ('class MtpObservedScheduler(', 'class Mtp1ObservedScheduler('),
        ('    DRAFT_TOKENS = 2','    DRAFT_TOKENS = 1'),
        ('\n\nclass Mtp4ObservedScheduler(MtpObservedScheduler):\n    DRAFT_TOKENS = 4\n','\n')]
    derivation=module.derive(source,target,replacements)
    with (PREP/'scheduler_derivation.json').open('x') as stream:
        stream.write(json.dumps(dict(exact_source_inverse=derivation,original_source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
            native_constructor_and_both_committed_observer_hooks_unchanged=True,
            scope='One-draft guard/class/metadata only. Existing2/4 source stays strict. No model/CUDA or performance admission.'),indent=2)+'\n')
    print(json.dumps(dict(prepared=True,target=str(target),exact_source_inverse=True,GPU_work_submitted=False)))
