"""Shared by the validator and run.py: where external-task environments live and how an actor is mounted."""
import json
from pathlib import Path
import subprocess
import tarfile

HERE = Path(__file__).resolve().parent
ENV = Path('/alex/gemma_swe_artifacts/opd_tasks_20261125/env')
RUNTIME = ENV / 'runtime'
TASKS = ENV / 'tasks'
STATUS = ENV / 'status.jsonl'
IMAGES = ENV / 'images'


def bundle_mounts(runtime=RUNTIME, task_env=HERE):
    """The ADK runtime bundle (bundle.py) and this directory, read-only, at the paths the harness expects."""
    return ['-v', f'{runtime}/adk:/opt/adk:ro', '-v', f'{runtime}/python:/opt/adk-python:ro',
            '-v', f'{runtime}/wheelhouse:/wheelhouse:ro', '-v', f'{task_env}:/task_env:ro']


def latest_status(path=STATUS):
    """instance_id -> its newest status row (the file is append-only, one row per attempt)."""
    rows = {}
    if Path(path).exists():
        for line in Path(path).read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                rows[row['instance_id']] = row
    return rows


def image_id(ref):
    """Local image id of a reference, or None when it is not present."""
    result = subprocess.run(['docker', 'image', 'inspect', '-f', '{{.Id}}', ref], capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None


def pull(ref, timeout=3600):
    """(ok, message). A pinned reference (repo@sha256:...) pulls exactly the validated image."""
    try:
        result = subprocess.run(['docker', 'pull', '-q', ref], capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return False, f'pull timed out after {timeout}s'
    return result.returncode == 0, (result.stderr or result.stdout).strip()[-300:]


def pinned(row):
    """The digest-pinned reference of a validated task image."""
    return row.get('actor_image') or row['image']


def layers(ref):
    """Uncompressed layer digests (diff ids) of a local image."""
    result = subprocess.run(['docker', 'image', 'inspect', '-f', '{{json .RootFS.Layers}}', ref],
                            capture_output=True, text=True)
    return set(json.loads(result.stdout)) if result.returncode == 0 else set()


def save(image, target, parent=None):
    """docker save | zstd, without the layers of `parent` (docker load skips layers it already has).

    True when written. The parent must be present (or loaded first) when the archive is loaded.
    """
    skip = {d.split(':', 1)[1] for d in layers(parent)} if parent else set()
    part = Path(f'{target}.part')
    part.parent.mkdir(parents=True, exist_ok=True)
    source = subprocess.Popen(['docker', 'save', image], stdout=subprocess.PIPE)
    sink = subprocess.Popen(['zstd', '-q', '-T2', '-3', '-f', '-o', str(part)], stdin=subprocess.PIPE)
    with tarfile.open(fileobj=source.stdout, mode='r|') as tar_in, tarfile.open(fileobj=sink.stdin, mode='w|') as tar_out:
        for member in tar_in:
            if member.name.startswith('blobs/sha256/') and member.name.rsplit('/', 1)[-1] in skip:
                continue
            tar_out.addfile(member, tar_in.extractfile(member) if member.isfile() else None)
    sink.stdin.close()
    if source.wait() or sink.wait():
        part.unlink(missing_ok=True)
        return False
    part.rename(target)
    return True


def load(archive, base=None, base_archive=None, timeout=3600):
    """(ok, message): a built image saved by save(), loaded again (its base first, when that is missing)."""
    try:
        for ref, path in ((base, base_archive), (None, archive)):
            if path and not (ref and image_id(ref)):
                result = subprocess.run(f'zstd -dc {path} | docker load -q', shell=True, capture_output=True,
                                        text=True, timeout=timeout)
                if result.returncode:
                    return False, (result.stderr or result.stdout).strip()[-300:]
    except subprocess.TimeoutExpired:
        return False, f'load timed out after {timeout}s'
    return True, ''
