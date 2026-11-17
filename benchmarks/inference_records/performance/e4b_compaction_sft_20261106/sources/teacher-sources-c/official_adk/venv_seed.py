"""Copy native pip bootstrap bytes into private venvs from a read-only seed."""
import base64
import csv
import hashlib
import importlib.util
import io
import json
import marshal
import os
from pathlib import Path
import shutil
import types
import venv


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_seed(original, source_prefix, output):
    """Capture only the native pip distribution and its three entry points."""
    records = list(original.glob('lib/python*/site-packages/pip-*.dist-info/RECORD'))
    assert len(records) == 1
    record = records[0]
    files = {}
    for row in csv.reader(record.read_text().splitlines()):
        source = (record.parent.parent / row[0]).resolve()
        relative = source.relative_to(original.resolve())
        assert source.is_file() and not source.is_symlink()
        target = output / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        files[str(relative)] = dict(sha256=digest(target), mode=target.stat().st_mode & 0o777)
    manifest = dict(source_prefix=source_prefix, record=str(record.relative_to(original)), files=files)
    with (output / 'seed.json').open('x') as stream:
        stream.write(json.dumps(manifest, indent=2) + '\n')
    return manifest


def relocate_code(code, old, new):
    return code.replace(co_filename=code.co_filename.replace(old, new),
        co_consts=tuple(relocate_code(value, old, new) if isinstance(value, types.CodeType) else value
                        for value in code.co_consts))


class SeededVenv:
    def __init__(self, seed):
        self.seed = Path(seed)
        assert os.statvfs(self.seed).f_flag & os.ST_RDONLY, 'Native seed must be a read-only mount'
        self.manifest = json.loads((self.seed / 'seed.json').read_text())
        for relative, expected in self.manifest['files'].items():
            source = self.seed / relative
            assert source.resolve().is_relative_to(self.seed.resolve())
            assert digest(source) == expected['sha256']
            assert source.stat().st_mode & 0o777 == expected['mode']

    def create(self, env_dir, **kwargs):
        seed, manifest = self.seed, self.manifest

        class Builder(venv.EnvBuilder):
            def _setup_pip(self, context):
                destination = Path(context.env_dir)
                old, new = manifest['source_prefix'], str(destination)
                for relative in manifest['files']:
                    source, target = seed / relative, destination / relative
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source, target)
                    if target.suffix == '.pyc':
                        data = target.read_bytes()
                        assert data[:4] == importlib.util.MAGIC_NUMBER
                        target.write_bytes(data[:16] + marshal.dumps(relocate_code(marshal.loads(data[16:]), old, new)))
                    elif relative.startswith('bin/'):
                        target.write_bytes(target.read_bytes().replace(old.encode(), new.encode()))
                record = destination / manifest['record']
                rows = list(csv.reader(record.read_text().splitlines()))
                for row in rows:
                    target = (record.parent.parent / row[0]).resolve()
                    assert target.is_relative_to(destination.resolve())
                    if row[1]:
                        assert row[1].startswith('sha256=')
                        data = target.read_bytes()
                        row[1] = 'sha256=' + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b'=').decode()
                        row[2] = str(len(data))
                buffer = io.StringIO(newline='')
                csv.writer(buffer).writerows(rows)
                record.write_text(buffer.getvalue(), newline='')

        Builder(**kwargs).create(env_dir)

    def __getattr__(self, name):
        return getattr(venv, name)


def install(seed):
    from swegemma.sandbox import subprocess as sandbox
    sandbox.venv = SeededVenv(seed)
