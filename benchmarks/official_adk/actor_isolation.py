"""Drop model shell commands to a private UID; keep gold inputs/root logs private."""
import json
import os
from pathlib import Path
import subprocess
import sys
import zlib


def cloak_gid(name):
    return 30000 + zlib.crc32(name.encode()) % 20000


def library_copies(name, roots=None):
    """Installed copies of a library outside any workspace, vendored ones included."""
    roots = roots or [p for p in sys.path if Path(p).name in ('site-packages', 'dist-packages')]
    found = [copy for root in roots for copy in
             [Path(root) / name, *Path(root).glob(f'*/_vendor/{name}'), *Path(root).glob(f'*/vendored/{name}')]
             if (copy / '__init__.py').is_file()]
    return sorted(set(found))


def cloak_libraries(names, roots=None):
    """Make installed copies of task libraries readable only through that library's group.

    A released copy of the library a task repairs already contains the fix. An acting UID gets
    every library group except its own task's, so dependencies keep working and the answer is hidden.
    """
    for name in names:
        for copy in library_copies(name, roots):
            for directory, _, files in os.walk(copy):
                for path in [directory, *(os.path.join(directory, file) for file in files)]:
                    os.chown(path, 0, cloak_gid(name))
                    os.chmod(path, os.stat(path).st_mode & ~0o007)


def install(episode, library=None, cloaked=()):
    from swegemma.context import SwegemmaContext
    from swegemma.sandbox import subprocess as sandbox
    uid = 20000 + os.getpid()
    others = [str(cloak_gid(name)) for name in cloaked if name != library]
    groups = '--groups=' + ','.join(others) if others else '--clear-groups'
    active = False
    start = SwegemmaContext.start_agent_session
    stop = SwegemmaContext.stop_agent_session
    execute = sandbox.execute_subprocess_command

    def guarded(command, **kwargs):
        if active:
            assert isinstance(command, list)
            command = ['setpriv', '--reuid', str(uid), '--regid', str(uid), groups,
                       '--bounding-set=-all', '--inh-caps=-all', '--no-new-privs', *command]
        return execute(command=command, **kwargs)

    def begin(context, *args, **kwargs):
        nonlocal active
        paths = context.docker.sandboxes[context.container_id]
        root = paths['root']
        for directory, dirs, files in os.walk(root, followlinks=False):
            os.chown(directory, uid, uid)
            for name in dirs + files:
                os.lchown(Path(directory) / name, uid, uid)
        # Test permissions as the exact acting UID, without revealing contents.
        hidden = [str(copy / '__init__.py') for copy in library_copies(library)] if library in cloaked else []
        visible = [str(copy / '__init__.py') for name in cloaked if name != library for copy in library_copies(name)]
        probe = subprocess.run(['setpriv', '--reuid', str(uid), '--regid', str(uid),
            groups, '--bounding-set=-all', '--no-new-privs', '/bin/bash', '-c',
            'test -w "$1" && test ! -r /private-input/data/tasks.jsonl && '
            'test ! -r /kaggle/working/episodes && '
            'test ! -r /opt/adk/lib/python3.12/site-packages/swegemma/harness/verification.py && '
            'for f in $HIDDEN; do test ! -r "$f" || exit 1; done && '
            'for f in $VISIBLE; do test -r "$f" || exit 1; done',
            'isolation-check', str(paths['workspace'])], capture_output=True,
            env=os.environ | dict(HIDDEN=' '.join(hidden), VISIBLE=' '.join(visible)))
        if probe.returncode:
            raise RuntimeError('Acting workspace permission check failed')
        (Path(episode) / 'actor_isolation.json').write_text(json.dumps(dict(uid=uid,
            private_gold_inputs=True, private_verifier=True, private_other_episodes=True,
            workspace_writable=True, probe_exit_code=probe.returncode,
            task_library_copies_hidden=len(hidden))) + '\n')
        result = start(context, *args, **kwargs)
        active = True
        return result

    def end(context, *args, **kwargs):
        nonlocal active
        active = False
        return stop(context, *args, **kwargs)

    sandbox.execute_subprocess_command = guarded
    SwegemmaContext.start_agent_session = begin
    SwegemmaContext.stop_agent_session = end
