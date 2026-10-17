"""Reuse immutable native prepared weights after checking every tensor's bytes.

The original snapshot routine still hashes the current240 prepared pairs.
Only its serialization step changes: identical bytes may use a symlink to a
retained snapshot. The original mmap reload and its hash checks stay unchanged.
"""
import argparse
import hashlib
import inspect
import json
from pathlib import Path
import sys
import traceback

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'rl_baselines'))
import qat_host_cache


def identity(path):
    info = Path(path).stat()
    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns]


def key_text(key):
    return json.dumps(key, separators=(',', ':'))


def create_receipt(torch, snapshot, expected_identity):
    snapshot = Path(snapshot).resolve()
    if identity(snapshot) != expected_identity:
        raise ValueError('Retained snapshot identity changed before indexing')
    values = torch.load(snapshot, map_location='cpu', weights_only=True, mmap=True)
    total = sum(t.numel()*t.element_size() for pair in values.values() for t in pair)
    if len(values) != 240 or total != qat_host_cache.PREPARED_BYTES:
        raise ValueError('Original240 native prepared pairs and byte count required')
    rows = {}
    for key, pair in values.items():
        if len(pair) != 2:
            raise ValueError('Native packed/scales pair required')
        rows[key_text(key)] = [hashlib.sha256(memoryview(t.contiguous().view(torch.uint8).numpy())).hexdigest()
                              for t in pair]
    if identity(snapshot) != expected_identity:
        raise ValueError('Retained snapshot changed during indexing')
    return dict(passed=True, snapshot=str(snapshot), identity=expected_identity,
        tensor_bytes=total, pairs=240, hashes=rows,
        scope='Every represented tensor hash in the retained immutable native prepared snapshot')


def bind(original, receipt, audit):
    if (not receipt.get('passed') or receipt.get('pairs') != 240
            or len(receipt.get('hashes', {})) != 240
            or receipt.get('tensor_bytes') != qat_host_cache.PREPARED_BYTES):
        raise ValueError('Complete native prepared snapshot receipt required')
    snapshot = Path(receipt['snapshot'])
    if identity(snapshot) != receipt['identity']:
        raise ValueError('Retained prepared snapshot changed')

    def reuse(values, path, hashes):
        if {key_text(key): value for key, value in hashes.items()} != receipt['hashes']:
            raise ValueError('Current prepared tensor bytes differ from retained snapshot')
        if identity(snapshot) != receipt['identity']:
            raise ValueError('Retained prepared snapshot changed before reuse')
        Path(path).symlink_to(snapshot)
        audit.setdefault('prepared_snapshot_reuse', []).append(dict(path=str(path),
            snapshot=str(snapshot), identity=receipt['identity'], pairs=240,
            all_current_tensor_hashes_exact=True, original_reload_unchanged=True))

    source = inspect.getsource(original)
    before, after = '    torch.save(values, path)\n', '    _reuse(values, path, hashes)\n'
    if source.count(before) != 1 or after in source:
        raise ValueError('Exact native snapshot serialization seam required')
    changed = source.replace(before, after, 1)
    if changed.replace(after, before, 1) != source:
        raise ValueError('Native snapshot source inverse failed')
    namespace = {**original.__globals__, '_reuse': reuse}
    exec(compile(changed, __file__+':checked_reuse', 'exec'), namespace)
    return namespace[original.__name__]


def run(plan, output):
    output.mkdir(parents=True, exist_ok=False)
    result = dict(passed=False, closed=False, plan=plan)
    try:
        import torch
        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
        if torch.cuda.is_initialized():
            raise ValueError('Snapshot indexing is CPU-only')
        result.update(create_receipt(torch, plan['snapshot'], plan['identity']))
    except BaseException as error:
        result.update(error=str(error), traceback=traceback.format_exc())
    finally:
        result['closed'] = True
        (output/'snapshot-receipt.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    raise SystemExit(run(json.loads(args.plan.read_text()), args.output))
