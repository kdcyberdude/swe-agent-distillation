"""Rebuild unchanged bounded PM collector and CPU rejection tests; never collect."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    source = Path(__file__).parent/'research/small_sft50_pm_collector.cpp'
    generated = a.output/'collector.cpp'
    shutil.copyfile(source, generated)
    sdk = Path('/home/kd/.local/opt/nvidia/nsight-compute/2026.3.1')
    libraries = [sdk/'host/target-linux-x64/libcupti.so.13.4',
        sdk/'target/linux-desktop-glibc_2_11_3-x64/libnvperf_host.so']
    for name, target in zip(('libcupti.so.13','libnvperf_host.so'), libraries):
        (a.output/name).symlink_to(target.resolve(strict=True))
    binary = a.output/'small_sft50_pm_collector'
    dependencies = a.output/'dependencies.d'
    command = [shutil.which('c++'), '-std=c++17', '-O2', '-pthread', '-MD', '-MF', str(dependencies),
        '-I/usr/local/cuda-13/include', str(generated), *[str(p) for p in libraries],
        '-l:libcuda.so.1', '-l:libnvidia-ml.so.1', '-ldl',
        '-Wl,-rpath,$ORIGIN:'+str(libraries[0].parent), '-o', str(binary)]
    with (a.output/'compile.stdout').open('x') as out, (a.output/'compile.stderr').open('x') as err:
        subprocess.run(command, stdout=out, stderr=err, timeout=90, check=True)
    result = subprocess.run([str(binary), '--self-test'], capture_output=True,
        text=True, timeout=15, check=True,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES='',
            LD_LIBRARY_PATH=str(a.output)+':'+str(libraries[0].parent)))
    (a.output/'self-test.stdout').write_text(result.stdout)
    (a.output/'self-test.stderr').write_text(result.stderr)
    tests = [json.loads(line) for line in result.stdout.splitlines()]
    if not any(row.get('status') == 'passed' and row.get('gpu_calls') == 0
            and row.get('rejection_cases',0) > 0 for row in tests):
        raise ValueError('Original CPU rejection tests required')
    headers = dependencies.read_text().replace('\\\n','').split(':',1)[1].split()
    if sha(source) != sha(generated):
        raise ValueError('Original collector source changed')
    (a.output/'result.json').write_text(json.dumps(dict(passed=True, GPU_calls=0,
        command=command, source_sha256=sha(source), binary=str(binary), binary_sha256=sha(binary),
        libraries_sha256={str(p):sha(p) for p in libraries},
        dependencies_sha256={name:sha(Path(name)) for name in headers}, CPU_tests=tests,
        counter_access='Still restricted; no collection or permission/driver/service change attempted',
        scope='Unchanged original five-metric/one-pass bounded collector, original owner/UUID/lease/CPU/RSS/time/image/overflow/timestamp guards. CPU build/self-tests only; no hardware-counter availability claim'), indent=2)+'\n')
