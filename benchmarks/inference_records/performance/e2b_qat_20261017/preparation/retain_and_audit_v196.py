"""Queue-owned CPU closure/readout of the bounded uni profile; no GPU use."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[4]
BASE=HERE.parent
JOB=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/adk-e2b-qat-native-uni-profile100-setup8-b128-w480-m120-20261018-v193'
RUN=Path(json.loads((JOB/'worker/campaign_location.json').read_text())['directory'])
audit=SimpleNamespace(RUN=RUN,RECORD=BASE/'runs_native_uni_profile_v193'/RUN.name)

if __name__=='__main__':
    spec=importlib.util.spec_from_file_location('uni_profile_audit',HERE/'audit_native_uni_profile_v196.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    module.audit('193')
