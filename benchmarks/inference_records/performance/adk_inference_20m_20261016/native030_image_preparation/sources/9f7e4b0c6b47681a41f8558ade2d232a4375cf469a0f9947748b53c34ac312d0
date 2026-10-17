"""CPU-only, resource-limited ADK overlay; leave native vLLM packages intact."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import time
from uuid import uuid4

from inference_bench import sha, write


INSTALL = r'''set -eu
apt-get update
DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends git
mkdir /wheelhouse
cp -a /source-wheelhouse/. /wheelhouse/
install -m 755 /source-uv /usr/local/bin/uv
python3 - <<'PY'
import importlib.metadata as m,json,os,sys
from pathlib import Path
names=('torch','torchvision','torchaudio','transformers','triton','vllm','numpy','tokenizers','safetensors')
installed={d.metadata['Name'].lower().replace('_','-') for d in m.distributions()}
versions={n:m.version(n) for n in names if n in installed}
Path('/opt/native-runtime-before.json').write_text(json.dumps(dict(python=sys.executable,path=os.environ['PATH'],versions=versions)))
Path('/opt/native-vllm-python').write_text(sys.executable)
Path('/opt/native-runtime-constraints.txt').write_text(''.join(n+'=='+v+'\n' for n,v in versions.items()))
PY
uv venv --python "$(cat /opt/native-vllm-python)" --system-site-packages /opt/adk
uv pip install --python /opt/adk/bin/python --constraints /opt/native-runtime-constraints.txt --find-links /wheelhouse \
 /wheelhouse/adk_eval_core-0.1.0-py3-none-any.whl /wheelhouse/adk_submission-0.2.13-py3-none-any.whl \
 /wheelhouse/google_adk-1.36.1-py3-none-any.whl /wheelhouse/google_genai-2.11.0-py3-none-any.whl \
 litellm==1.82.4 fastapi==0.136.0 starlette==0.52.1 pytest==8.4.2 docker==7.1.0 pandas==2.3.3
# uv's resolver does not reuse inherited CUDA wheels. Swegemma uses the native
# inherited Torch/vision/Transformers/Accelerate; check its requirements below.
uv pip install --python /opt/adk/bin/python --no-deps /wheelhouse/swegemma-0.2.11-py3-none-any.whl
/opt/adk/bin/python - <<'PY'
import importlib.metadata as m
from packaging.requirements import Requirement
for name in ('swegemma','adk-submission','adk-eval-core','google-adk','google-genai','litellm'):
    for text in m.requires(name) or []:
        requirement=Requirement(text)
        if requirement.marker is None or requirement.marker.evaluate({'extra':''}):
            assert m.version(requirement.name) in requirement.specifier,(name,text,m.version(requirement.name))
PY
python3 - <<'PY'
import importlib.metadata as m,json
from pathlib import Path
before=json.loads(Path('/opt/native-runtime-before.json').read_text())
assert before['versions']=={n:m.version(n) for n in before['versions']},'Native vLLM environment changed'
PY
'''

METADATA = '''import importlib.metadata as m,json,os,sys
from pathlib import Path
names={d.metadata['Name'] for d in m.distributions() if d.metadata.get('Name')}
print(json.dumps(dict(python=sys.executable,path=os.environ['PATH'],versions={n:m.version(n) for n in sorted(names)},native=json.loads(Path('/opt/native-runtime-before.json').read_text()))))'''


def run(args, spec):
    args.output.mkdir(parents=True, exist_ok=False)
    def stop(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)
    prepared = Path(spec['prepared'])
    for name, digest in spec['prepared_sources_sha256'].items():
        if sha(prepared / name) != digest:
            raise ValueError(f'Prepared input changed: {name}')
    if sha(Path(spec['uv_binary'])) != spec['uv_binary_sha256']:
        raise ValueError('Pinned uv executable changed')
    write(args.output / 'provenance.json', dict(spec=spec, source_sha256=sha(Path(__file__)),
        scope='CPU-only image preparation; no model inference and no GPU devices mounted.'))
    deadline = time.monotonic() + 3600
    owner = Path('/proc') / str(spec['base_pull_pid'])
    while subprocess.run(['docker', 'image', 'inspect', spec['base_image']], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode:
        if (not owner.exists() or (owner / 'stat').read_text().split()[21] != spec['base_pull_start_ticks']
                or time.monotonic() >= deadline):
            raise RuntimeError('Original image pull is no longer live or exceeded the preparation wait; inspect its handle')
        write(args.output / 'wait.json', dict(waiting_for_image=spec['base_image'], verified_live_pull_pid=spec['base_pull_pid'], observed_monotonic=time.monotonic()))
        time.sleep(15)
    base_image_id = subprocess.check_output(['docker', 'image', 'inspect', '-f', '{{.Id}}', spec['base_image']], text=True).strip()
    write(args.output / 'base_image.json', dict(image=spec['base_image'], image_id=base_image_id))
    name = 'adk-image-prep-' + uuid4().hex[:12]
    cache = Path(spec['cache'])
    cache.mkdir(parents=True, exist_ok=True)
    command = ['docker', 'run', '-i', '--runtime=runc', '--name', name, '--cpus=2', '--memory=10g',
        '--pids-limit=512', '--cpuset-cpus=' + ','.join(map(str, sorted(os.sched_getaffinity(0)))),
        '-e', 'NVIDIA_VISIBLE_DEVICES=void', '-e', 'CUDA_VISIBLE_DEVICES=', '-e', 'UV_CACHE_DIR=/uv-cache',
        '-e', 'OMP_NUM_THREADS=1', '-e', 'OPENBLAS_NUM_THREADS=1',
        '--mount', f'type=bind,source={prepared / "wheelhouse"},target=/source-wheelhouse,readonly',
        '--mount', f'type=bind,source={spec["uv_binary"]},target=/source-uv,readonly',
        '--mount', f'type=bind,source={cache},target=/uv-cache',
        '--entrypoint', '/usr/bin/timeout', base_image_id, '3000', '/bin/bash', '-s']
    write(args.output / 'install.json', dict(command=command, script=INSTALL))
    try:
        with (args.output / 'install.log').open('w') as output:
            subprocess.run(command, input=INSTALL, text=True, stdout=output, stderr=subprocess.STDOUT, timeout=3100, check=True)
        # docker cp streams a tar archive; extract just this owned metadata file.
        subprocess.run(['docker', 'cp', name + ':/opt/native-runtime-before.json', str(args.output / 'native_runtime.json')], check=True)
        native = json.loads((args.output / 'native_runtime.json').read_text())
        if native['versions']['vllm'] != spec['vllm_version']:
            raise ValueError('Pulled image does not contain the declared native vLLM version')
        commit = ['docker', 'commit', '--change', 'ENV PATH=/opt/adk/bin:' + native['path'],
            '--change', 'ENV NVIDIA_VISIBLE_DEVICES=all',
            '--change', 'ENV UV_CACHE_DIR=/kaggle/working/cache/uv', name, spec['image']]
        subprocess.run(commit, check=True)
    finally:
        if not (args.output / 'native_runtime.json').exists():
            subprocess.run(['docker', 'cp', name + ':/opt/native-runtime-before.json', str(args.output / 'native_runtime.json')],
                           capture_output=True, timeout=20)
        subprocess.run(['docker', 'rm', '-f', name], capture_output=True, timeout=20)
    image_id = subprocess.check_output(['docker', 'image', 'inspect', '-f', '{{.Id}}', spec['image']], text=True).strip()
    metadata = json.loads(subprocess.check_output(['docker', 'run', '--rm', '--runtime=runc', '--cpus=2', '--memory=10g',
        '-e', 'NVIDIA_VISIBLE_DEVICES=void', '-e', 'CUDA_VISIBLE_DEVICES=', '--entrypoint', '/opt/adk/bin/python',
        image_id, '-c', METADATA], text=True))
    write(args.output / 'runtime_versions.json', metadata)
    lock = json.loads((prepared / 'source-lock.json').read_text())
    if any(metadata['versions'][n] != v for n, v in lock['package_versions'].items()):
        raise ValueError('ADK package versions differ from the pinned compatibility lock')
    root = Path(__file__).resolve().parents[2]
    command = ['docker', 'run', '--rm', '--runtime=runc', '--cpus=2', '--memory=10g',
        '-e', 'NVIDIA_VISIBLE_DEVICES=void', '-e', 'CUDA_VISIBLE_DEVICES=', '-e', 'OMP_NUM_THREADS=1',
        '-e', 'PYTHONDONTWRITEBYTECODE=1', '--mount', f'type=bind,source={root},target=/repo,readonly',
        '--workdir=/repo',
        '--entrypoint', '/opt/adk/bin/python', image_id, '-B', '-m', 'pytest', '-q', '-rs', '-p', 'no:cacheprovider',
        '/repo/benchmarks/tests/test_official_adk_benchmark.py', '/repo/benchmarks/tests/test_official_adk_reference.py',
        '/repo/benchmarks/tests/test_official_adk_runtime.py', '/repo/benchmarks/training_perf/test_inference_adk_metrics.py']
    with (args.output / 'cpu_tests.log').open('w') as output:
        subprocess.run(command, stdout=output, stderr=subprocess.STDOUT, timeout=180, check=True)
    config = json.loads((prepared / 'run-config.json').read_text())
    config.update(native_vllm_python=native['python'], prebuilt_serving_image=True)
    config_path = prepared / '.run-config.json.tmp'
    write(config_path, config)
    config_path.replace(prepared / 'run-config.json')
    write(args.output / 'completion.json', dict(completed=True, prepared=str(prepared), image=spec['image'], image_id=image_id,
        prepared_sources_sha256={str(p.relative_to(prepared)): sha(p) for p in prepared.rglob('*')
            if p.is_file() and 'wheelhouse' not in p.parts},
        scope='CPU image/environment and actual ADK library checks completed; no20minute measurement or kernel qualification yet.'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args, json.loads(args.spec.read_text()))
