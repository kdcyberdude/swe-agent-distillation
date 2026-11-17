"""Build a network-disabled test-dependency layer over the pinned ADK image.

The layer adds declared test dependencies without changing any existing package.
It contains no task tests, reference patches, model weights, or agent settings.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
import subprocess


BASE_IMAGE = 'gemma-swe-adk-perf:0.30.0-split-v1'
WHEELS = (
    'asttokens-3.0.2-py3-none-any.whl',
    'blinker-1.9.0-py3-none-any.whl',
    'brotlicffi-1.2.0.2-cp39-abi3-manylinux2014_x86_64.manylinux_2_17_x86_64.manylinux_2_28_x86_64.whl',
    'decorator-5.3.1-py3-none-any.whl',
    'dirty_equals-0.9.0-py3-none-any.whl',
    'executing-2.2.1-py2.py3-none-any.whl',
    'flask-3.1.3-py3-none-any.whl',
    'greenlet-3.5.6-cp312-cp312-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl',
    'httpbin-0.10.4-py2.py3-none-any.whl',
    'inline_snapshot-0.35.4-py3-none-any.whl',
    'itsdangerous-2.2.0-py3-none-any.whl',
    'pytest_httpbin-2.1.0-py3-none-any.whl',
    'werkzeug-3.1.8-py3-none-any.whl',
)
PROVIDED_FASTAPI_WHEELS = (
    'asttokens-3.0.2-py3-none-any.whl',
    'dirty_equals-0.11-py3-none-any.whl',
    'executing-2.2.1-py2.py3-none-any.whl',
    'inline_snapshot-0.35.4-py3-none-any.whl',
)


def package_versions():
    return {distribution.metadata['Name'].lower().replace('_', '-'): distribution.version
            for distribution in importlib.metadata.distributions()}


def audit_packages(before, after):
    changed = {name: (version, after.get(name)) for name, version in before.items()
               if after.get(name) != version}
    if changed:
        raise RuntimeError(f'Test overlay changed pre-existing packages: {changed}')
    return {name: version for name, version in after.items() if name not in before}


def install_layer(context):
    """Executed only in the disposable Docker build stage's ADK interpreter."""
    context = Path(context)
    manifest = json.loads((context / 'wheels.json').read_text())
    for name, expected in manifest.items():
        actual = hashlib.sha256((context / 'wheels' / name).read_bytes()).hexdigest()
        if actual != expected:
            raise RuntimeError(f'Wheel digest mismatch: {name}')
    before = package_versions()
    subprocess.run(['uv', 'pip', 'install', '--python', '/opt/adk/bin/python',
                    '--no-index', '--find-links', str(context / 'wheels'),
                    *[str(context / 'wheels' / name) for name in manifest]], check=True)
    after = package_versions()
    added = audit_packages(before, after)
    (context / 'packages.json').write_text(json.dumps({
        'before': before, 'after': after, 'added': added,
        'existing_packages_changed': False, 'wheel_sha256': manifest,
    }, indent=2) + '\n')


def stage_context(wheelhouses, output, base_image, wheels=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output / 'wheels').mkdir()
    manifest = {}
    for name in WHEELS if wheels is None else wheels:
        candidates = [Path(root) / name for root in wheelhouses if (Path(root) / name).is_file()]
        if not candidates:
            raise FileNotFoundError(f'Required offline wheel missing: {name}')
        digests = {hashlib.sha256(path.read_bytes()).hexdigest() for path in candidates}
        if len(digests) != 1:
            raise RuntimeError(f'Conflicting wheel bytes: {name}')
        manifest[name] = digests.pop()
        shutil.copy2(candidates[0], output / 'wheels' / name)
    (output / 'wheels.json').write_text(json.dumps(manifest, indent=2) + '\n')
    shutil.copy2(__file__, output / 'test_environment.py')
    (output / 'Dockerfile').write_text(
        f'FROM {base_image}\n'
        'COPY . /opt/gemma-test-environment/\n'
        'RUN /opt/adk/bin/python /opt/gemma-test-environment/test_environment.py '
        '--install-layer /opt/gemma-test-environment\n')
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--install-layer', type=Path)
    parser.add_argument('--wheelhouse', action='append', type=Path, default=[])
    parser.add_argument('--output', type=Path)
    parser.add_argument('--base-image', default=BASE_IMAGE)
    parser.add_argument('--tag', default='gemma-swe-adk-eval:20261106-testdeps')
    parser.add_argument('--variant', choices=['declared-testdeps', 'provided-fastapi'],
                        default='declared-testdeps')
    args = parser.parse_args()
    if args.install_layer:
        install_layer(args.install_layer)
        return
    if not args.wheelhouse or not args.output:
        parser.error('--wheelhouse and --output are required when building')
    base = subprocess.check_output(['docker', 'image', 'inspect', '--format', '{{.Id}}',
                                    args.base_image], text=True).strip()
    wheels = WHEELS if args.variant == 'declared-testdeps' else PROVIDED_FASTAPI_WHEELS
    manifest = stage_context(args.wheelhouse, args.output, base, wheels)
    subprocess.run(['docker', 'build', '--network=none', '--cpu-period=100000',
                    '--cpu-quota=400000', '--memory=12g', '--tag', args.tag,
                    str(args.output)], check=True)
    image_id = subprocess.check_output(['docker', 'image', 'inspect', '--format', '{{.Id}}',
                                        args.tag], text=True).strip()
    receipt = {'base_image_id': base, 'image_id': image_id, 'tag': args.tag,
               'wheel_sha256': manifest, 'build_network': 'none', 'variant': args.variant}
    (args.output / 'build.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
