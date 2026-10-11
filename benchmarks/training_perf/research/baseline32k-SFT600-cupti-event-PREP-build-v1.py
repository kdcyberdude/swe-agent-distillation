"""Source-only exact PREP for a held <=45s all6 event clock witness."""
import importlib.util
from pathlib import Path

HERE=Path(__file__).resolve().parent
PREFIX='baseline32k-SFT600-cupti-event-'
spec=importlib.util.spec_from_file_location('event_PREP_worker',HERE/(PREFIX+'probe-worker-v1.py'))
worker=importlib.util.module_from_spec(spec);spec.loader.exec_module(worker)
CUDA=Path('/usr/local/cuda/targets/x86_64-linux')
LOCAL_API=[CUDA/'include'/name for name in (
    'cupti.h','cupti_activity.h','cupti_callbacks.h','cupti_runtime_cbid.h','cupti_driver_cbid.h',
    'generated_cuda_runtime_api_meta.h','generated_cuda_meta.h','cuda_runtime_api.h')]
LIBRARIES=[(CUDA/'lib/libcupti.so').resolve(),(CUDA/'lib/libcudart.so').resolve()]
DEPENDENCIES=HERE/(PREFIX+'helper-v1.d')
FILES=[HERE/(PREFIX+name) for name in ('helper-v1.c','helper-v1.so','probe-worker-v1.py',
    'probe-controller-v1.py','PREP-build-v1.py','CPUproof-v1.py','root-v1.py')]
FILES += [HERE/name for name in ('baseline32k-large-sft-sustained-worker-v1.py',
    'pm_sft_pcie_controller_v1.py','pm_sft_pcie_nvml_v1.py')]
FILES += [HERE.parent/'gpu_queue.py']
FILES += [worker.native.PREP]


def build():
    original=worker.read(worker.native.PREP)
    headers=[Path(p).resolve() for p in DEPENDENCIES.read_text().replace('\\\n',' ').split(':',1)[1].split()
        if Path(p).suffix=='.h']
    return dict(schema='baseline32k_CUPTI_event_clock_probe_PREP_v1',default_off=True,
        dispatch_allowed=False,job_label='baseline32k-SFT600-cupti-event-clock-probe-v1',
        GPU_UUIDs=original['GPU_UUIDs'],operation=worker.OPERATION,cost=worker.COST,timeout_seconds=45,
        source_sha256={str(path):worker.sha(path) for path in FILES},
        local_API_sha256={str(path):worker.sha(path) for path in [*LOCAL_API,*headers,*LIBRARIES]},
        native_libraries=list(map(str,LIBRARIES)),
        compile=dict(compiler='/usr/bin/cc',flags=['-std=c11','-O2','-fPIC','-shared','-Wall','-Wextra','-Werror'],
            include=str(CUDA/'include'),libraries=str(CUDA/'lib'),link=['cupti','cudart','m','pthread']),
        held=['Root source review/fresh existing seven-FD admission before any native API',
            'Actual192-event all6 witness needed; deviceTimestamp normalization currently unknown',
            'Loaded native SFT event coverage/host clock uncertainty/observer overhead remain unqualified'],
        performance_qualified=False,training_quality_qualified=False,ten_minute_qualified=False)


if __name__=='__main__':
    print('Default-off source producer; CPUproof owns exclusive new PREP output.')
