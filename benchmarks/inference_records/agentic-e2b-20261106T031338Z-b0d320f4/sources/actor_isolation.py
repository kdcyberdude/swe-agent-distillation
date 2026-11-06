"""Drop model shell commands to a private UID; keep gold inputs/root logs private."""
import json
import os
from pathlib import Path
import subprocess


def install(episode):
    from swegemma.context import SwegemmaContext
    from swegemma.sandbox import subprocess as sandbox
    uid = 20000 + os.getpid()
    active = False
    start = SwegemmaContext.start_agent_session
    stop = SwegemmaContext.stop_agent_session
    execute = sandbox.execute_subprocess_command

    def guarded(command, **kwargs):
        if active:
            assert isinstance(command, list)
            command = ['setpriv', '--reuid', str(uid), '--regid', str(uid), '--clear-groups',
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
        probe = subprocess.run(['setpriv', '--reuid', str(uid), '--regid', str(uid),
            '--clear-groups', '--bounding-set=-all', '--no-new-privs', '/bin/bash', '-c',
            'test -w "$1" && test ! -r /private-input/data/tasks.jsonl && '
            'test ! -r /kaggle/working/episodes && '
            'test ! -r /opt/adk/lib/python3.12/site-packages/swegemma/harness/verification.py',
            'isolation-check', str(paths['workspace'])], capture_output=True)
        if probe.returncode:
            raise RuntimeError('Acting workspace permission check failed')
        (Path(episode) / 'actor_isolation.json').write_text(json.dumps(dict(uid=uid,
            private_gold_inputs=True, private_verifier=True, private_other_episodes=True,
            workspace_writable=True, probe_exit_code=probe.returncode)) + '\n')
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
