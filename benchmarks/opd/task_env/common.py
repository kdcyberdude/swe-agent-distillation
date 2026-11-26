"""Shared by the validator and run.py: where external-task environments live and how an actor is mounted."""
import base64
import io
import json
import os
from pathlib import Path
import shutil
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


def complete_lines(path):
    """The whole lines of an append-only file: a last line still being written (no newline yet) is left for the
    next read, so a reader never sees half a row."""
    text = Path(path).read_text() if Path(path).exists() else ''
    return text[:text.rfind('\n') + 1].splitlines()


def latest_status(path=STATUS):
    """instance_id -> its newest status row (the file is append-only, one row per attempt). A row with
    `requeued: true` clears the task: its earlier failure was the infrastructure's (network, disk), not the task's."""
    rows = {}
    for line in complete_lines(path):
        if line.strip():
            row = json.loads(line)
            if row.get('requeued'):
                rows.pop(row['instance_id'], None)
            else:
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
    """The reference a validated task image runs by: its image id (the same after a reload from the archive,
    which restores tags but not registry digests), else its digest-pinned name."""
    return row.get('image_id') or row.get('actor_image') or row['image']


LAYERS = IMAGES / 'layers'
INDEX = IMAGES / 'index.jsonl'


def archived(path=INDEX):
    """instance_id -> newest archive row (written by the validator after each validated image)."""
    return latest_status(path)


def save(image, name, timeout=3600, root=IMAGES):
    """Archive a local image under IMAGES: its layers once each in the shared store (zstd, by diff id: images
    that share base layers share files) and a small manifest IMAGES/<name>.json. Returns the manifest path.
    With another `root` (the spill directory on / when /alex is full), new layers and the manifest go there and
    each new layer gets a symlink in LAYERS, so load() reads either store unchanged."""
    inspect = json.loads(subprocess.check_output(['docker', 'image', 'inspect', image], text=True))[0]
    layer_ids = [d.split(':', 1)[1] for d in inspect['RootFS']['Layers']]
    store = Path(root) / 'layers'
    LAYERS.mkdir(parents=True, exist_ok=True)
    store.mkdir(parents=True, exist_ok=True)
    files, sizes = {}, {}
    source = subprocess.Popen(['docker', 'save', image], stdout=subprocess.PIPE)
    try:
        with tarfile.open(fileobj=source.stdout, mode='r|') as tar:
            for member in tar:
                digest = member.name.rsplit('/', 1)[-1]
                if member.isfile() and member.name.startswith('blobs/sha256/') and digest in layer_ids:
                    sizes[digest] = member.size
                    target = LAYERS / f'{digest}.zst'
                    stream = tar.extractfile(member)
                    if target.exists():
                        while stream.read(1 << 20):
                            pass
                        continue
                    stored = store / f'{digest}.zst'
                    part = Path(f'{stored}.{os.getpid()}.part')
                    sink = subprocess.Popen(['zstd', '-q', '-T2', '-3', '-f', '-o', str(part)], stdin=subprocess.PIPE)
                    shutil.copyfileobj(stream, sink.stdin, 1 << 20)
                    sink.stdin.close()
                    if sink.wait(timeout=timeout):
                        raise RuntimeError(f'zstd failed for layer {digest}')
                    part.rename(stored)
                    if stored != target:
                        link = Path(f'{target}.{os.getpid()}.link')
                        link.unlink(missing_ok=True)
                        link.symlink_to(stored)
                        link.rename(target)
                elif member.isfile():
                    files[member.name] = base64.b64encode(tar.extractfile(member).read()).decode()
                elif member.isdir():
                    files[member.name + '/'] = None
    finally:
        if source.wait(timeout=timeout):
            raise RuntimeError(f'docker save {image} failed')
    missing = [d for d in layer_ids if d not in sizes]
    if missing:
        raise RuntimeError(f'docker save {image}: layers not in the stream: {missing[:2]}')
    manifest = Path(root) / f'{name}.json'
    tmp = Path(f'{manifest}.part')
    tmp.write_text(json.dumps(dict(image=image, image_id=inspect['Id'], layers=layer_ids, sizes=sizes, files=files)))
    tmp.rename(manifest)
    return manifest


def local_chains():
    """Layer chains of local images: a layer is skipped on load when its whole chain prefix is present."""
    ids = subprocess.run(['docker', 'image', 'ls', '-q', '--no-trunc'], capture_output=True, text=True).stdout.split()
    chains = set()
    if ids:
        for value in json.loads(subprocess.check_output(['docker', 'image', 'inspect', *sorted(set(ids))], text=True)):
            layers = tuple(value['RootFS'].get('Layers') or ())
            chains.update(layers[:k] for k in range(1, len(layers) + 1))
    return chains


def load(manifest, timeout=3600):
    """(ok, message): load an image archived by save(); only layers docker does not have are streamed."""
    meta = json.loads(Path(manifest).read_text())
    if image_id(meta['image_id']):
        return True, 'present'
    chains, full = local_chains(), tuple(f'sha256:{d}' for d in meta['layers'])
    have = max((k for k in range(len(full) + 1) if k == 0 or full[:k] in chains), default=0)
    needed = set(meta['layers'][have:])
    try:
        sink = subprocess.Popen(['docker', 'load', '-q'], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT)
        with tarfile.open(fileobj=sink.stdin, mode='w|') as tar:
            for name, data in meta['files'].items():
                info = tarfile.TarInfo(name.rstrip('/'))
                if data is None:
                    info.type, info.mode = tarfile.DIRTYPE, 0o755
                    tar.addfile(info)
                    continue
                raw = base64.b64decode(data)
                info.size, info.mode = len(raw), 0o644
                tar.addfile(info, io.BytesIO(raw))
            for digest in sorted(needed):
                info = tarfile.TarInfo(f'blobs/sha256/{digest}')
                info.size, info.mode = meta['sizes'][digest], 0o644
                # On stdin: zstd ignores a symlinked input path, and layers spilled to / are symlinks in LAYERS.
                with open(LAYERS / f'{digest}.zst', 'rb') as layer:
                    source = subprocess.Popen(['zstd', '-dc'], stdin=layer, stdout=subprocess.PIPE)
                tar.addfile(info, source.stdout)
                if source.wait(timeout=timeout):
                    return False, f'layer {digest} unreadable'
        sink.stdin.close()
        output = sink.stdout.read().decode(errors='replace')
        if sink.wait(timeout=timeout):
            return False, output.strip()[-300:]
    except (OSError, subprocess.TimeoutExpired) as error:
        return False, f'load failed: {error}'[:300]
    return (True, '') if image_id(meta['image_id']) else (False, 'loaded image has another id')
