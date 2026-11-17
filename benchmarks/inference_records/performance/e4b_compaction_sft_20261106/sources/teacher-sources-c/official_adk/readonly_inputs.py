"""Reuse organizer snapshots/wheels from their read-only input mount.

The native sandbox still validates destinations and creates private mutable
workspaces. Only immutable archive/wheel copies become read-only aliases.
"""
import os
from pathlib import Path
import shutil
import uuid


class InputCopies:
    def __init__(self, data, wheels=None):
        self.data = Path(data).resolve()
        self.wheels = Path(wheels).resolve() if wheels is not None else self.data / 'wheels'

    def __getattr__(self, name):
        return getattr(shutil, name)

    def copy2(self, source, destination, *args, **kwargs):
        resolved = Path(source).resolve()
        snapshot = resolved.parent == self.data / 'snapshots' and resolved.suffix == '.tgz'
        wheel = resolved.is_relative_to(self.wheels) and resolved.suffix == '.whl'
        if (snapshot or wheel) and os.statvfs(resolved).f_flag & os.ST_RDONLY:
            destination = Path(destination)
            if destination.is_dir():
                destination /= resolved.name
            temporary = destination.with_name(destination.name + '.input-alias-' + uuid.uuid4().hex)
            temporary.symlink_to(resolved)
            os.replace(temporary, destination)
            return str(destination)
        return shutil.copy2(source, destination, *args, **kwargs)

    def copytree(self, source, destination, *args, **kwargs):
        kwargs.setdefault('copy_function', self.copy2)
        return shutil.copytree(source, destination, *args, **kwargs)


def install(data, wheels=None):
    from swegemma.sandbox import subprocess as sandbox
    sandbox.shutil = InputCopies(data, wheels)
