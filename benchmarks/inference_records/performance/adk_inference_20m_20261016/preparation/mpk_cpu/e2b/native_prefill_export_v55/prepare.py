"""Freeze the V2 host-metadata export adapter after CPU and image import checks."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
ART = Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016')
REC = ROOT / 'benchmarks/inference_records/performance/adk_inference_20m_20261016'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')


def main():
    if os.environ.get('CUDA_VISIBLE_DEVICES', '') != '':
        raise ValueError('CPU-only preparation')
    bundle = ART / 'e2b_native_prefill_export_candidate_v55'
    proof = ART / 'e2b_native_prefill_export_CPU_v55'
    bundle.mkdir(exist_ok=False)
    proof.mkdir(exist_ok=False)
    sources = sorted(path for path in HERE.iterdir() if path.is_file())
    pins = {str(path): sha(path) for path in sources}
    command = [sys.executable, '-B', '-m', 'unittest', 'discover', '-s', str(HERE), '-p', 'test_*.py', '-v']
    result = subprocess.run(command, capture_output=True, text=True, timeout=20)
    write(proof / 'tests.json', dict(command=command, returncode=result.returncode, stdout=result.stdout, stderr=result.stderr))
    result.check_returncode()
    paths = [HERE / 'native_export.py', HERE.parent / 'integration_v4/cache_binding.py',
        HERE.parent / 'model_gelu_v52/decode_graph_v3.py']
    paths += [HERE.parent / 'native_previous_copy_v45' / name for name in
        ('inference_e2b_native_state.py', 'inference_e2b_native_identity.py')]
    for path in paths:
        shutil.copyfile(path, bundle / path.name)
    probe = "import inspect,json,sys;from pathlib import Path;import native_export;assert Path(native_export.__file__).parent==Path(" + repr(str(bundle)) + ");assert all(n not in sys.modules for n in ('torch','vllm','mirage'));print(json.dumps(dict(import_passed=True,base=native_export.E2BNativePrefillExport.__bases__[0].__name__,methods={n:str(inspect.signature(getattr(native_export.E2BNativePrefillExport,n))) for n in ('e2b_native_state','e2b_export_arm','e2b_export_take')},CUDA_calls=0)))"
    image = ['docker', 'run', '--rm', '--network', 'none', '--cpus', '1', '--cpuset-cpus', '31', '--memory', '1g',
        '-e', 'CUDA_VISIBLE_DEVICES=', '-e', 'PYTHONDONTWRITEBYTECODE=1', '-e', 'PYTHONPATH=' + str(bundle),
        '--mount', f'type=bind,source={bundle},target={bundle},readonly', '--entrypoint', '/usr/bin/python3',
        'sha256:bfbd20c53bba1d3430fb1a1d554a254813d1b26d446b1ce53be1f8c175609399', '-B', '-c', probe]
    result = subprocess.run(image, capture_output=True, text=True, timeout=20)
    write(proof / 'image_import.json', dict(command=image, returncode=result.returncode, stdout=result.stdout, stderr=result.stderr))
    result.check_returncode()
    assert pins == {str(path): sha(path) for path in sources}
    write(proof / 'result.json', dict(passed=True, CPU_cases=5, actual_image_import_passed=True,
        source_sha256=pins, runtime_source_sha256={str(path): sha(path) for path in bundle.iterdir()},
        CUDA_calls=0, model_startups=0, GPU_jobs=0, cache_values_qualified=False,
        first_token_qualified=False, full_model_qualified=False, speed_qualified=False))
    prep = REC / 'preparation/mpk_cpu/e2b/native_prefill_export_v55'
    prep.mkdir(exist_ok=False)
    shutil.copytree(proof, prep / 'CPU')
    shutil.copytree(bundle, prep / 'sources')
    shutil.copytree(ART / 'e2b_native_export_ABI_v53', prep / 'pinned_native_ABI')
    for path in sources:
        shutil.copyfile(path, prep / path.name)
    print(json.dumps(dict(passed=True, CPU_cases=5, actual_image_import_passed=True, GPU_jobs=0)))


if __name__ == '__main__':
    main()
