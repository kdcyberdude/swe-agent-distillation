"""Fetch pinned native Flash/CUTLASS headers for the bounded coloring prototype."""
import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import tarfile
import urllib.request


PACKAGES = (
    ('flash', 'Dao-AILab/flash-attention', '6c4f74fb338e0c3cdb07ac6f5eab5f54fc367c15'),
    ('cutlass', 'NVIDIA/cutlass', 'da5e086dab31d63815acafdac9a9c5893b1c69e2'),
)


def fetch(output, name, repository, revision):
    url = f'https://codeload.github.com/{repository}/tar.gz/{revision}'
    with urllib.request.urlopen(url, timeout=30) as response:
        archive = response.read(128*2**20 + 1)
    assert len(archive) <= 128*2**20, 'Source archive exceeds declared bound'
    files, total = {}, 0
    prefix = repository.split('/')[-1]+'-'+revision
    with tarfile.open(fileobj=io.BytesIO(archive), mode='r:gz') as source:
        for member in source:
            parts = PurePosixPath(member.name).parts
            assert parts and parts[0] == prefix and '..' not in parts
            relative = PurePosixPath(*parts[1:])
            license_file = str(relative) in ('LICENSE', 'LICENSE.txt', 'NOTICE', 'AUTHORS')
            header = (name == 'cutlass' and parts[1:2] == ('include',)
                      or name == 'flash' and parts[1:4] == ('csrc', 'flash_attn', 'src')
                      and relative.suffix in ('.h', '.hpp', '.cuh'))
            if not member.isfile() or not (license_file or header):
                continue
            assert member.size <= 8*2**20
            data = source.extractfile(member).read()
            assert len(data) == member.size
            total += len(data)
            assert total <= 128*2**20 and len(files) < 10000
            path = output/name/relative
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('xb') as stream:
                stream.write(data)
            files[str(relative)] = hashlib.sha256(data).hexdigest()
    assert 'LICENSE' in files or 'LICENSE.txt' in files
    return dict(repository=repository, revision=revision, url=url,
                archive_sha256=hashlib.sha256(archive).hexdigest(),
                archive_bytes=len(archive), retained_bytes=total, files=files)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    packages = {name:fetch(args.output, name, repository, revision)
                for name, repository, revision in PACKAGES}
    assert packages['flash']['files']['csrc/flash_attn/src/flash_bwd_kernel.h'] == \
        'e5667e3eafc52d602bd1fec464eeaecd463080ceb56f0ae69402ca21eec78c25'
    assert (args.output/'cutlass/include/cute/tensor.hpp').is_file()
    assert (args.output/'flash/csrc/flash_attn/src/flash_bwd_preprocess_kernel.h').is_file()
    (args.output/'result.json').write_text(json.dumps(dict(passed=True, packages=packages,
        scope='Pinned source preparation only; imports no Torch/CUDA and executes no fetched code. '
              'Only regular header/license files retained, with bounded archive/output bytes. '
              'No build, kernel correctness, repeatability, speed or MFU evidence.'), indent=2)+'\n')


if __name__ == '__main__':
    main()
