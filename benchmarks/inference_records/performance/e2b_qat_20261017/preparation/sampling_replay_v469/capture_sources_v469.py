"""Extract exact installed sampling/PRNG sources without importing CUDA."""
import hashlib
import json
from pathlib import Path
import subprocess

PREP = Path(__file__).parent
SCRIPT = """import json,sys
from pathlib import Path
root=Path('/usr/local/lib/python3.12/dist-packages/vllm/v1/worker/gpu/sample')
files={str(p):p.read_text() for p in root.glob('*.py') if p.name in ('sampler.py','topk_topp.py')}
files['directory']=[p.name for p in root.iterdir()]
for s in sys.path:
 p=Path(s)/'triton/language/random.py'
 if p.is_file():files[str(p)]=p.read_text()
print(json.dumps(files))
"""
command = ['docker', 'run', '--rm', '--pull=never', '--runtime=runc', '--network=none',
    '--read-only', '--cap-drop=ALL', '--cpus=1', '--memory=2g', '--memory-swap=2g',
    '--pids-limit=32', '-e', 'NVIDIA_VISIBLE_DEVICES=void', '-e', 'CUDA_VISIBLE_DEVICES=',
    '-e', 'PYTHONDONTWRITEBYTECODE=1', '--entrypoint=/usr/bin/python3',
    'sha256:bfbd20c53bba1d3430fb1a1d554a254813d1b26d446b1ce53be1f8c175609399', '-c', SCRIPT]
result = subprocess.run(command, text=True, capture_output=True, timeout=45)
receipt = dict(command=command, exit_code=result.returncode, stderr=result.stderr)
(PREP / 'CPU_source_capture_v469.json').write_text(json.dumps(receipt, indent=2) + '\n')
assert result.returncode == 0, result.stderr
files = json.loads(result.stdout)
manifest = []
for path, body in files.items():
    if path == 'directory':
        continue
    output = PREP / ('native_' + Path(path).name)
    output.write_text(body)
    manifest.append(dict(container_path=path, retained=str(output),
        sha256=hashlib.sha256(output.read_bytes()).hexdigest(), bytes=output.stat().st_size))
receipt.update(files=manifest, directory=files.get('directory'),
    scope='Pinned-image source extraction only: CPU1/RAM2GiB/no network/no CUDA. No sampler changes.')
(PREP / 'CPU_source_capture_v469.json').write_text(json.dumps(receipt, indent=2) + '\n')
print(json.dumps(dict(files=manifest, directory=files.get('directory'))))
