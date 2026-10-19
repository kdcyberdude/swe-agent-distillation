"""CPU-only ADK import sharing, with a fresh isolated process for every task."""
import argparse
import gc
import json
import os
from pathlib import Path
import re
import signal
import socket
import sys
import time
import traceback


def request(directory, message, timeout):
    # A /proc directory FD also handles host run paths longer than AF_UNIX's
    # path limit. The container binds the same inode through /kaggle/working.
    expires = time.monotonic() + timeout
    def remaining():
        value = expires - time.monotonic()
        if value <= 0:
            raise TimeoutError('Fork RPC total reply budget exhausted')
        return value
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        with socket.socket(socket.AF_UNIX) as client:
            client.settimeout(remaining())
            client.connect(f'/proc/self/fd/{fd}/fork.sock')
            client.settimeout(remaining())
            client.sendall(json.dumps(message).encode() + b'\n')
            client.settimeout(remaining())
            with client.makefile('rb') as stream:
                return json.loads(stream.readline(4096))
    finally:
        os.close(fd)


def preload():
    gc.disable()
    import runtime
    runtime.setup_environment()
    from swegemma.evaluate import Evaluator
    from swegemma.harness import agent_runner
    from google.adk.apps import compaction
    from google.adk.models.lite_llm import LiteLLMClient, LiteLlm
    from adk_submission import VllmConfig, VllmServer, discover_adapters
    from readonly_inputs import install
    install(runtime.DATA)
    from venv_seed import install as install_venv_seed
    install_venv_seed("/native-pip-seed")
    print(json.dumps(dict(type="native_pip_seed", path="/native-pip-seed",
        manifest_sha256=__import__("hashlib").sha256(Path("/native-pip-seed/seed.json").read_bytes()).hexdigest())), flush=True)
    from shared_git_cached_snapshot import CachedSharedGit
    combined = CachedSharedGit(runtime.DATA, "/git-seed", "/snapshot-cache",
        Path("/reproduction/selected-tasks.json"))
    combined.install()
    print(json.dumps(dict(type="shared_git_seed", path="/git-seed",
        manifest_sha256=__import__("hashlib").sha256(Path("/git-seed/manifest.json").read_bytes()).hexdigest())), flush=True)
    print(json.dumps(dict(type="combined_snapshot_cache", path="/snapshot-cache",
        manifest_sha256=__import__("hashlib").sha256(Path("/snapshot-cache/manifest.json").read_bytes()).hexdigest(),
        helper_sha256=__import__("hashlib").sha256(Path(__file__).with_name("shared_git_cached_snapshot.py").read_bytes()).hexdigest(),
        validation_seconds=combined.validation_seconds, private_copy=True, cache_readonly=True)), flush=True)
    if len(list(Path('/proc/self/task').iterdir())) != 1 or 'torch' in sys.modules:
        raise RuntimeError('ADK preload must remain single-threaded and independent of CUDA')
    gc.freeze()
    return runtime


def isolate_serving(cpus):
    """Pin existing serving threads inside this owned runtime PID namespace."""
    command=Path('/proc/1/cmdline').read_bytes().split(b'\0')
    if b'/reproduction/runtime.py' not in command or b'serve' not in command:
        raise RuntimeError('Require the owned serving-container PID namespace')
    allowed=os.sched_getaffinity(0)
    if (not cpus or any(type(cpu) is not int for cpu in cpus)
            or not set(cpus)<allowed):
        raise ValueError('Serving CPUs must be a nonempty proper subset of admitted CPUs')
    rows={}
    def threads():
        for process in Path('/proc').iterdir():
            if not process.name.isdecimal() or int(process.name)==os.getpid():continue
            try:
                for thread in (process/'task').iterdir():yield int(process.name),int(thread.name)
            except FileNotFoundError:continue
    for pid,tid in threads():
        try:
            before=sorted(os.sched_getaffinity(tid));os.sched_setaffinity(tid,cpus)
            rows[tid]=dict(pid=pid,tid=tid,before=before,after=sorted(os.sched_getaffinity(tid)))
        except ProcessLookupError:continue
    verified=0
    for pid,tid in threads():
        try:actual=os.sched_getaffinity(tid)
        except ProcessLookupError:continue
        if actual!=set(cpus):raise RuntimeError('Serving thread was not isolated before task startup')
        verified+=1
    if not verified:raise RuntimeError('No serving threads were verified')
    return dict(allowed_CPUs=sorted(allowed),server_CPUs=sorted(cpus),threads=list(rows.values()),
                live_threads_verified=verified)


def serve(directory, evaluate, capacity, seconds, *, actor_nice=0, actor_cpus=None):
    if type(actor_nice) is not int or not 0 <= actor_nice <= 19:
        raise ValueError('Actor niceness must be an integer from0 through19')
    directory = Path(directory)
    if len(list(Path('/proc/self/task').iterdir())) != 1:
        raise RuntimeError('Task forks require a single-threaded parent')
    original_cpus=os.sched_getaffinity(0)
    if actor_cpus is not None:
        if (not actor_cpus or any(type(cpu) is not int for cpu in actor_cpus)
                or not set(actor_cpus)<=original_cpus):
            raise ValueError('Actor CPUs must be a nonempty subset of admitted CPUs')
        os.sched_setaffinity(0,actor_cpus)
    children = {}
    stopping = False
    def stop(signum, frame):
        nonlocal stopping
        stopping = True
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    deadline = time.monotonic() + seconds
    path = directory / 'fork.sock'
    with socket.socket(socket.AF_UNIX) as listener:
        fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
        try:
            listener.bind(f'/proc/self/fd/{fd}/fork.sock')
        finally:
            os.close(fd)
        owner = directory.stat()
        os.chown(path, owner.st_uid, owner.st_gid)
        os.chmod(path, 0o600)
        listener.listen(capacity)
        listener.settimeout(.02)
        (directory / 'fork_ready.json').write_text(json.dumps(dict(pid=os.getpid(), capacity=capacity,
            threads=len(list(Path('/proc/self/task').iterdir())), cuda_initialized=False,
            parent_nice=os.getpriority(os.PRIO_PROCESS,0), actor_nice=actor_nice,
            parent_CPUs=sorted(os.sched_getaffinity(0)))) + '\n')
        try:
            while children or not stopping:
                now = time.monotonic()
                stopping |= now >= deadline
                for pid, job in list(children.items()):
                    done, status = os.waitpid(pid, os.WNOHANG)
                    if done:
                        code = 124 if job['interrupted'] else os.waitstatus_to_exitcode(status)
                        try:
                            job['connection'].sendall(json.dumps(dict(exit_code=code)).encode() + b'\n')
                        except BrokenPipeError:
                            pass  # The host may already have exhausted its deadline.
                        job['connection'].close()
                        del children[pid]
                    elif now >= job['deadline'] or stopping:
                        try:
                            if not job['interrupted']:
                                os.killpg(pid, signal.SIGINT)
                                job.update(interrupted=True, kill_at=now + 10)
                            elif now >= job['kill_at']:
                                os.killpg(pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass  # Exited between the nonblocking wait and signal.
                if stopping:
                    time.sleep(.02)
                    continue
                try:
                    connection, _ = listener.accept()
                except TimeoutError:
                    continue
                connection.settimeout(2)
                with connection.makefile('rb') as stream:
                    message = json.loads(stream.readline(4096))
                if message.get('stop') is True:
                    stopping = True
                    connection.sendall(b'{"exit_code":0}\n')
                    connection.close()
                    continue
                key = message['episode_key']
                if (not re.fullmatch(r'[A-Za-z0-9_-]+', key)
                        or not re.fullmatch(r'[A-Za-z0-9_-]+', message['instance_id'])
                        or len(children) >= capacity):
                    raise ValueError('Invalid task namespace or exceeded admitted capacity')
                if message['deadline'] <= time.monotonic():
                    connection.sendall(b'{"exit_code":124}\n')
                    connection.close()
                    continue
                pid = os.fork()
                if pid == 0:
                    try:
                        os.setpgrp()
                        listener.close()
                        connection.close()
                        for job in children.values():
                            job['connection'].close()
                        signal.signal(signal.SIGINT, signal.default_int_handler)
                        signal.signal(signal.SIGTERM, signal.default_int_handler)
                        if time.monotonic() >= message['deadline']:
                            os._exit(124)
                        gc.enable()
                        with (directory / 'episodes' / key / 'actor_stderr.log').open('w') as log:
                            os.dup2(log.fileno(), 1)
                            os.dup2(log.fileno(), 2)
                            if actor_nice:
                                os.nice(actor_nice)
                            print(json.dumps(dict(type='actor_scheduler',pid=os.getpid(),
                                nice=os.getpriority(os.PRIO_PROCESS,0),
                                CPUs=sorted(os.sched_getaffinity(0)))),flush=True)
                            evaluate(message['instance_id'], key)
                            log.flush()
                        sys.stdout.flush()
                        sys.stderr.flush()
                        os._exit(0)
                    except BaseException:
                        traceback.print_exc()
                        os._exit(1)
                try:
                    os.setpgid(pid, pid)
                except ProcessLookupError:
                    pass
                children[pid] = dict(connection=connection, deadline=message['deadline'], interrupted=False)
        finally:
            for pid, job in children.items():
                try:
                    os.killpg(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                os.waitpid(pid, 0)
                job['connection'].close()
            path.unlink()
            if actor_cpus is not None:os.sched_setaffinity(0,original_cpus)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('serve', 'task', 'stop', 'isolate-serving'))
    parser.add_argument('--cpus',type=int,nargs='+')
    parser.add_argument('--directory', type=Path, default=Path('/kaggle/working'))
    parser.add_argument('--seconds', type=float, default=900)
    parser.add_argument('--deadline', type=float)
    parser.add_argument('--capacity', type=int)
    parser.add_argument('--instance')
    parser.add_argument('--episode-key')
    args = parser.parse_args()
    if args.mode == 'isolate-serving':
        print(json.dumps(isolate_serving(args.cpus)),flush=True)
    elif args.mode == 'serve':
        runtime = preload()
        config = json.loads((args.directory / 'config.json').read_text())
        serve(args.directory, lambda instance, key: runtime.evaluate(config.copy(), instance, key),
              args.capacity, args.seconds, actor_nice=config.get('actor_nice',0),
              actor_cpus=config.get('actor_cpus'))
    elif args.mode == 'stop':
        raise SystemExit(request(args.directory, dict(stop=True), 2)['exit_code'])
    else:
        deadline = args.deadline if args.deadline is not None else time.monotonic() + args.seconds
        message = dict(instance_id=args.instance, episode_key=args.episode_key,
                       deadline=deadline)
        # Allow the parent's10s escalation and listener/reaping delay, while
        # staying below the host's20s worker-exit grace.
        raise SystemExit(request(args.directory, message, max(0, deadline - time.monotonic()) + 16)['exit_code'])
