"""Run the subprocess sandbox on a task image's own Python (installed into the ADK runtime bundle).

The organizer's SubprocessManager builds each sandbox venv from the interpreter running the harness, with
the harness's site-packages appended. In an external-task actor the harness runs on the bundled Python 3.12
while the task's dependencies live in the image's interpreter (any version). With OPD_TASK_PYTHON set, the
venv is built from that interpreter with its site-packages, and nothing of the harness is added to it.
The harness's own helper scripts (`python3 -S -c ...`: patch application, pytest.ini/conftest setup) need
Python >= 3.9 and only the standard library; they run on the bundled CPython 3.12, as they do on the official
image's Python 3.12. Agent commands, the acting UID, the workspace and the verifier's pytest command are
unchanged.
"""
import importlib.abc
import importlib.util
import os
import re
import subprocess
import sys
import types


HELPER = re.compile(r'(^|&&\s*|;\s*)python3 -S -c ')
HARNESS_PYTHON = '/opt/adk-python/bin/python3.12'


def patch(module, python):
    def create(env_dir, system_site_packages=False, clear=False, symlinks=False, with_pip=False, **_):
        command = [python, '-m', 'venv', '--without-pip', '--system-site-packages', str(env_dir)]
        if clear:
            command.insert(-1, '--clear')
        subprocess.run(command, check=True, capture_output=True, timeout=300)
        # A task interpreter that is itself a venv (a repository .venv): --system-site-packages reaches only its
        # base interpreter, so its own site directories (with their .pth files) are added to the new venv.
        sites = subprocess.run([python, '-c', 'import sys, sysconfig; p = sysconfig.get_paths(); '
                                'print(sys.prefix != sys.base_prefix); print(p["purelib"]); print(p["platlib"])'],
                               check=True, stdout=subprocess.PIPE, universal_newlines=True, timeout=120,
                               cwd='/').stdout.split('\n')
        if sites[0] == 'True':
            out = subprocess.run([os.path.join(str(env_dir), 'bin', 'python'), '-c', 'import sysconfig; '
                                  'print(sysconfig.get_paths()["purelib"])'], check=True, stdout=subprocess.PIPE,
                                 universal_newlines=True, timeout=120, cwd='/').stdout.strip()
            with open(os.path.join(out, '_opd_task_venv.pth'), 'w') as stream:
                stream.write(''.join('import site; site.addsitedir(%r)\n' % p for p in dict.fromkeys(sites[1:3]) if p))

    module.venv = types.SimpleNamespace(create=create)
    init = module.SubprocessManager.__init__

    def __init__(self, *args, **kwargs):
        init(self, *args, **kwargs)
        self.system_site_packages = False  # No `_host_env.pth`: the harness's packages stay out of the task venv.

    module.SubprocessManager.__init__ = __init__
    run_command = module.SubprocessManager.exec

    def exec(self, sandbox_id, command, *args, **kwargs):
        return run_command(self, sandbox_id, HELPER.sub(r'\1' + HARNESS_PYTHON + ' -S -c ', command), *args, **kwargs)

    module.SubprocessManager.exec = exec
    module.OPD_TASK_PYTHON = python
    module.OPD_HOOK_VERSION = 2  # 2: a task interpreter that is a venv keeps its site directories.


class Finder(importlib.abc.MetaPathFinder):
    def __init__(self, python):
        self.python = python

    def find_spec(self, name, path, target=None):
        if name != 'swegemma.sandbox.subprocess':
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(name)
        run = spec.loader.exec_module

        def exec_module(module):
            run(module)
            patch(module, self.python)

        spec.loader.exec_module = exec_module
        return spec


def install():
    python = os.environ.get('OPD_TASK_PYTHON')
    if python and not any(isinstance(f, Finder) for f in sys.meta_path):
        sys.meta_path.insert(0, Finder(python))
