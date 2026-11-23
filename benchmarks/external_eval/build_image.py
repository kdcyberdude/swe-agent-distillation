"""Step 3b: build gemma-swe-external-eval:<date> over the pinned ADK image, offline at build time.

1. Freeze the base image's packages as constraints (pre-existing versions may not change).
2. In a networked, labelled helper container from the base image, `pip wheel` the per-repo
   runtime/test requirements in deps.json under those constraints -> wheelhouse.
3. Stage a context (wheels + sha256 manifest + src-layout import hook) and `docker build
   --network=none`; the layer installs only missing packages and audits that nothing pre-existing
   changed. Receipt: <out>/build.json.

python3 benchmarks/external_eval/build_image.py --out /alex/gemma_swe_artifacts/external_eval_20261123/image \
  --tag gemma-swe-external-eval:20261123
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE_IMAGE = 'gemma-swe-adk-perf:0.30.0-split-v1'
LABEL = 'external_eval=1'

INSTALL_LAYER = r'''
import importlib.metadata, json, subprocess, sys, hashlib
from pathlib import Path
ctx = Path('/opt/external-eval')
manifest = json.loads((ctx / 'wheels.json').read_text())
for name, digest in manifest.items():
    assert hashlib.sha256((ctx / 'wheels' / name).read_bytes()).hexdigest() == digest, name
def versions():
    return {d.metadata['Name'].lower().replace('_', '-'): d.version for d in importlib.metadata.distributions()}
before = versions()
reqs = (ctx / 'requirements.txt').read_text().split()
subprocess.run(['uv', 'pip', 'install', '--python', '/opt/adk/bin/python', '--no-index', '--find-links',
                str(ctx / 'wheels'), '-c', str(ctx / 'constraints.txt'), *reqs], check=True)
after = versions()
changed = {k: (v, after.get(k)) for k, v in before.items() if after.get(k) != v}
if changed:
    sys.exit(f'pre-existing packages changed: {changed}')
added = {k: v for k, v in after.items() if k not in before}
(ctx / 'packages.json').write_text(json.dumps(dict(added=added, existing_packages_changed=False), indent=1) + '\n')
print(json.dumps(added, indent=1))
'''


def run(cmd, **kw):
    print('+', ' '.join(cmd), flush=True)
    return subprocess.run(cmd, check=True, **kw)


def base_freeze(base: str) -> list[str]:
    out = subprocess.run(['docker', 'run', '--rm', '--network', 'none', '--label', LABEL, '--entrypoint',
                          '/opt/adk/bin/python', base, '-m', 'pip', 'list', '--format=freeze'],
                         check=True, capture_output=True, text=True).stdout
    return [l for l in out.splitlines() if '==' in l and '+' not in l]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--tag', required=True)
    parser.add_argument('--base-image', default=BASE_IMAGE)
    parser.add_argument('--deps', type=Path, default=HERE / 'deps.json')
    args = parser.parse_args()
    deps = json.loads(args.deps.read_text())
    reqs = sorted({r for repo, items in deps.items() if not repo.startswith('_') for r in items})
    base_id = subprocess.check_output(['docker', 'image', 'inspect', '--format', '{{.Id}}', args.base_image],
                                      text=True).strip()
    ctx = args.out / 'context'
    if ctx.exists():
        shutil.rmtree(ctx)
    (ctx / 'wheels').mkdir(parents=True)
    constraints = base_freeze(args.base_image)
    (ctx / 'constraints.txt').write_text('\n'.join(constraints) + '\n')
    (ctx / 'requirements.txt').write_text('\n'.join(reqs) + '\n')
    wheelhouse = args.out / 'wheelhouse'
    wheelhouse.mkdir(parents=True, exist_ok=True)
    # Networked helper: resolve and build wheels only (no install), under the base constraints.
    run(['docker', 'run', '--rm', '--label', LABEL, '--cpus', '4', '--memory', '8g',
         '-v', f'{ctx}:/ctx:ro', '-v', f'{wheelhouse}:/out', '--entrypoint', '/bin/bash', args.base_image, '-c',
         'cd /tmp && /opt/adk/bin/python -m pip wheel --quiet --disable-pip-version-check -w /out '
         '-c /ctx/constraints.txt -r /ctx/requirements.txt && chown -R %d:%d /out' % (1000, 1000)])
    manifest = {}
    for whl in sorted(wheelhouse.glob('*.whl')):
        shutil.copy2(whl, ctx / 'wheels' / whl.name)
        manifest[whl.name] = hashlib.sha256(whl.read_bytes()).hexdigest()
    (ctx / 'wheels.json').write_text(json.dumps(manifest, indent=1) + '\n')
    (ctx / 'install_layer.py').write_text(INSTALL_LAYER)
    shutil.copy2(HERE / 'external_eval_hook.py', ctx / 'external_eval_hook.py')
    (ctx / 'Dockerfile').write_text(
        f'FROM {args.base_image}\n'
        'COPY . /opt/external-eval/\n'
        'RUN /opt/adk/bin/python /opt/external-eval/install_layer.py \\\n'
        ' && cp /opt/external-eval/external_eval_hook.py /usr/local/lib/python3.12/dist-packages/ \\\n'
        ' && echo "import external_eval_hook" > /usr/local/lib/python3.12/dist-packages/zz_external_eval.pth \\\n'
        ' && rm -rf /opt/external-eval/wheels \\\n'
        ' && chmod -R a+rX /opt/external-eval /usr/local/lib/python3.12/dist-packages/external_eval_hook.py '
        '/usr/local/lib/python3.12/dist-packages/zz_external_eval.pth\n'
        f'LABEL external_eval.base_image_id="{base_id}"\n')
    run(['docker', 'build', '--network=none', '--cpu-period=100000', '--cpu-quota=400000', '--memory=12g',
         '--label', LABEL, '--tag', args.tag, str(ctx)])
    image_id = subprocess.check_output(['docker', 'image', 'inspect', '--format', '{{.Id}}', args.tag], text=True).strip()
    added = subprocess.run(['docker', 'run', '--rm', '--network', 'none', '--label', LABEL, '--entrypoint', 'cat',
                            args.tag, '/opt/external-eval/packages.json'], capture_output=True, text=True).stdout
    receipt = dict(base_image=args.base_image, base_image_id=base_id, image_id=image_id, tag=args.tag,
                   requirements=reqs, deps_by_repo=deps, wheel_sha256=manifest, build_network='none',
                   installed=json.loads(added) if added else None,
                   import_hook='src-layout task code first (external_eval_hook.py)')
    (args.out / 'build.json').write_text(json.dumps(receipt, indent=1) + '\n')
    print(json.dumps(dict(tag=args.tag, image_id=image_id, added=receipt['installed']), indent=1))


if __name__ == '__main__':
    main()
