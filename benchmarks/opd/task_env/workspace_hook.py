# Installed into an external task image's interpreter (any Python 3) through a .pth file.
#
# The image installed the repository from REPO (often in editable mode). Inside a sandbox, PYTHONPATH names
# the episode workspace (a git checkout); every import path under REPO is moved to the same place in that
# workspace, so the task's code is imported from the files the agent edits and the verifier tests. A
# src-layout package is put first, as the training image's train_env_hook does. Import order only: no
# files, tests or fixes are added.
import os
import sys

REPO = '__OPD_REPO__'
# Import paths under REPO that the image's .pth files add; recorded as root, because the acting UID cannot
# see REPO and site.py drops .pth entries it cannot stat.
REPO_PATHS = __OPD_REPO_PATHS__
# The interpreter's own venv when it lives in REPO (REPO/.venv): its paths stay where they are.
KEEP = '__OPD_KEEP__'


def _moved(path, workspace):
    if isinstance(path, str) and KEEP and (path == KEEP or path.startswith(KEEP + os.sep)):
        return path
    if isinstance(path, str) and (path == REPO or path.startswith(REPO + os.sep)):
        return workspace + path[len(REPO):]
    return path


def _apply():
    workspace = None
    for entry in os.environ.get('PYTHONPATH', '').split(os.pathsep):
        if entry and os.path.isdir(os.path.join(entry, '.git')):
            workspace = entry
            break
    if not workspace:
        return
    sys.path[:] = [_moved(p, workspace) for p in sys.path]
    for path in REPO_PATHS:
        if _moved(path, workspace) not in sys.path:
            sys.path.append(_moved(path, workspace))
    for name, module in list(sys.modules.items()):
        if name.startswith('__editable__') and name.endswith('_finder'):
            for attribute in ('MAPPING', 'NAMESPACES'):
                table = getattr(module, attribute, None)
                if isinstance(table, dict):
                    for key, value in list(table.items()):
                        table[key] = ([_moved(v, workspace) for v in value] if isinstance(value, list)
                                      else _moved(value, workspace))
    src = os.path.join(workspace, 'src')
    if os.path.isdir(src) and any(os.path.isfile(os.path.join(src, n, '__init__.py')) for n in os.listdir(src)):
        if src in sys.path:
            sys.path.remove(src)
        sys.path.insert(0, src)


try:
    _apply()
except Exception:
    pass
