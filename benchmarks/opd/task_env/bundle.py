"""Build the ADK runtime bundle that external-task actors mount read-only into a task's own image.

    DIR/python      standalone CPython 3.12 (uv), mounted at /opt/adk-python
    DIR/adk         the training image's /opt/adk venv, re-pointed at that Python, without system site-packages,
                    plus opd_sandbox_hook (sandbox_hook.py) and its .pth; mounted at /opt/adk
    DIR/wheelhouse  the training image's /wheelhouse (runtime.serve checks it against source-lock.json)
    DIR/bundle.json source image id, Python version and a digest of the bundle's file list

The organizer packages (swegemma, adk_eval_core, adk_submission) are made 0700 here, because the mount is
read-only and single_gpu_runtime's chmod cannot run in the container.

    python benchmarks/opd/task_env/bundle.py /alex/gemma_swe_artifacts/opd_tasks_20261125/env/runtime
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
IMAGE = 'gemma-swe-train-env:20261123-v3'
PRIVATE = ['swegemma', 'adk_eval_core', 'adk_submission']


def digest(root):
    files = sorted(str(p.relative_to(root)) + ':' + str(p.lstat().st_size) for p in root.rglob('*'))
    return hashlib.sha256('\n'.join(files).encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('dir', type=Path)
    args = parser.parse_args()
    root = args.dir
    root.mkdir(parents=True, exist_ok=True)
    if not (root / 'python').exists():
        env = dict(os.environ, UV_CACHE_DIR=str(root / 'uv-cache'), UV_PYTHON_INSTALL_DIR=str(root / 'pythons'))
        subprocess.run(['uv', 'python', 'install', '3.12'], env=env, check=True)
        installed = next(p for p in (root / 'pythons').iterdir() if p.is_dir() and not p.is_symlink())
        installed.rename(root / 'python')
        shutil.rmtree(root / 'pythons')
        shutil.rmtree(root / 'uv-cache', ignore_errors=True)
    if not (root / 'adk').exists():
        name = f'opd-task-env-bundle-{os.getpid()}'
        subprocess.run(['docker', 'create', '--name', name, IMAGE, 'true'], check=True, capture_output=True)
        try:
            subprocess.run(['docker', 'cp', f'{name}:/opt/adk', str(root / 'adk')], check=True)
            subprocess.run(['docker', 'cp', f'{name}:/wheelhouse', str(root / 'wheelhouse')], check=True)
        finally:
            subprocess.run(['docker', 'rm', name], capture_output=True)
    version = subprocess.check_output([str(root / 'python/bin/python3.12'), '-c',
                                       'import platform; print(platform.python_version())'], text=True).strip()
    adk = root / 'adk'
    (adk / 'pyvenv.cfg').write_text(f'home = /opt/adk-python/bin\nimplementation = CPython\nversion_info = {version}\n'
                                    'include-system-site-packages = false\n')
    python = adk / 'bin/python'
    if python.is_symlink() or python.exists():
        python.unlink()
    python.symlink_to('/opt/adk-python/bin/python3.12')
    site = adk / 'lib/python3.12/site-packages'
    shutil.copyfile(HERE / 'sandbox_hook.py', site / 'opd_sandbox_hook.py')
    (site / 'opd_sandbox_hook.pth').write_text('import opd_sandbox_hook; opd_sandbox_hook.install()\n')
    for name in PRIVATE:
        os.chmod(site / name, 0o700)
    image = subprocess.check_output(['docker', 'image', 'inspect', '-f', '{{.Id}}', IMAGE], text=True).strip()
    manifest = dict(source_image=IMAGE, source_image_id=image, python_version=version,
                    sandbox_hook_sha256=hashlib.sha256((HERE / 'sandbox_hook.py').read_bytes()).hexdigest(),
                    files_digest=digest(root / 'adk'))
    (root / 'bundle.json').write_text(json.dumps(manifest, indent=1) + '\n')
    print(json.dumps(manifest))


if __name__ == '__main__':
    main()
