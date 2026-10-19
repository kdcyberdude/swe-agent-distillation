"""Preserve large traces in reconstructable chunks and verify an /alex mirror."""
import hashlib
import json
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
ARTIFACT = Path('/alex/gemma_swe_artifacts/hardware_diagnostics/nvme_reproduction_20261018_v176')
LIMIT = 64 * 1024 * 1024


def digest(paths):
    value = hashlib.sha256()
    for path in paths:
        with path.open('rb') as stream:
            while block := stream.read(1024 * 1024):
                value.update(block)
    return value.hexdigest()


for path in sorted(HERE.glob('*/model_calls.jsonl')):
    size = path.stat().st_size
    if size <= LIMIT:
        continue
    original_hash = digest([path])
    raw = ARTIFACT / 'synthetic_model_calls' / path.parent.name / path.name
    raw.parent.mkdir(parents=True, exist_ok=True)
    if raw.exists():
        raise RuntimeError('Raw preservation destination already exists: ' + str(raw))
    shutil.copy2(path, raw)
    if digest([raw]) != original_hash:
        raise RuntimeError('Raw copy verification failed')
    parts = []
    with path.open('rb') as stream:
        while block := stream.read(LIMIT):
            part = path.with_name(path.name + f'.part{len(parts):03d}')
            with part.open('xb') as target:
                target.write(block)
            parts.append(part)
    if digest(parts) != original_hash:
        raise RuntimeError('Chunk reconstruction verification failed')
    path.with_name('model_calls_manifest.json').write_text(json.dumps(dict(
        filename=path.name, bytes=size, sha256=original_hash,
        stored_paths=[p.name for p in parts], original_preserved_at=str(raw),
        reconstruction='Concatenate stored_paths in order to recover the exact original bytes.'), indent=2) + '\n')
    # The original bytes exist both as a verified full copy and verified chunks.
    path.unlink()
    print('Preserved and chunked', path.parent.name, size, flush=True)

files = sorted(path for path in HERE.rglob('*') if path.is_file())
if any(path.is_symlink() for path in files):
    raise RuntimeError('Unexpected symlink in retained evidence')
manifest = {str(path.relative_to(HERE)): dict(bytes=path.stat().st_size, sha256=digest([path]))
            for path in files if path.name != 'retention_manifest.json' or path.parent != HERE}
(HERE / 'retention_manifest.json').write_text(json.dumps(dict(
    source=str(HERE), mirror=str(ARTIFACT / 'retained_evidence'), files=manifest,
    total_bytes=sum(x['bytes'] for x in manifest.values()),
    scope='Diagnostic sources, logs, firmware receipts, model-call bytes and partial/error inference snapshots. Private backup contents and inventory are excluded.'), indent=2) + '\n')
mirror = ARTIFACT / 'retained_evidence'
shutil.copytree(HERE, mirror)
for name, entry in manifest.items():
    path = mirror / name
    if path.stat().st_size != entry['bytes'] or digest([path]) != entry['sha256']:
        raise RuntimeError('Mirror verification failed: ' + name)
if digest([HERE / 'retention_manifest.json']) != digest([mirror / 'retention_manifest.json']):
    raise RuntimeError('Manifest copy mismatch')
print(json.dumps(dict(verified=True, files=len(manifest), bytes=sum(x['bytes'] for x in manifest.values()), mirror=str(mirror))), flush=True)
