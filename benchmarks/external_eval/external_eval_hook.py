"""External-eval test environment: import a src-layout task's own code before any installed release.

Runs at interpreter start through zz_external_eval.pth (same mechanism and src rule as the
training image's train_env_hook). It changes import order only; it adds no task tests or fixes.
"""
import os
import sys


def _apply():
    workspace = next((p for p in os.environ.get('PYTHONPATH', '').split(os.pathsep)
                      if p and os.path.isdir(os.path.join(p, '.git'))), None)
    if not workspace:
        return
    src = os.path.join(workspace, 'src')
    if os.path.isdir(src) and any(os.path.isfile(os.path.join(src, name, '__init__.py')) for name in os.listdir(src)):
        sys.path.insert(0, src)


try:
    _apply()
except Exception:
    pass
