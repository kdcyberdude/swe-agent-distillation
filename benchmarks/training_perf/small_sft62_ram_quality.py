"""Score an immutable anonymous-RAM update17 state with the original native scorer."""
import argparse
from contextlib import contextmanager
import ctypes
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONTROL = Path('/alex/gemma_swe_artifacts/small_sft15_20261013/small-sft15-cache16-control17-20261013-v3/rank2.training-state.safetensors')
# Installed Linux UAPI; this Anaconda Python omits the memfd/seal wrappers.
F_ADD_SEALS, F_GET_SEALS, SEALS = 1033, 1034, 0xF


@contextmanager
def sealed_state(tensors):
    from safetensors.torch import save
    if len(tensors) != 400:
        raise ValueError('Actual100 adapter and300 Adam tensors required')
    blob = save(tensors)
    if len(blob) >= 50*2**20:
        raise ValueError('RAM snapshot exceeded original50MiB bound')
    libc = ctypes.CDLL(None, use_errno=True)
    create = libc.memfd_create
    create.argtypes, create.restype = [ctypes.c_char_p, ctypes.c_uint], ctypes.c_int
    descriptor = create(b'small-sft62-update17', 2)  # MFD_ALLOW_SEALING
    if descriptor < 0:
        raise OSError(ctypes.get_errno(), 'memfd_create failed')
    try:
        with os.fdopen(os.dup(descriptor), 'wb') as stream:
            stream.write(blob)
        fcntl.fcntl(descriptor, F_ADD_SEALS, SEALS)
        yield descriptor
    finally:
        os.close(descriptor)


def ram_endpoint(descriptor, metadata_path):
    import torch
    from safetensors.torch import load
    path = Path('/proc/self/fd')/str(descriptor)
    if (not os.readlink(path).startswith('/memfd:small-sft62-update17')
            or fcntl.fcntl(descriptor, F_GET_SEALS) & SEALS != SEALS
            or os.fstat(descriptor).st_size >= 50*2**20):
        raise ValueError('Immutable bounded anonymous RAM state required')
    metadata = json.loads(metadata_path.read_text())
    records = metadata['tensors']
    if (metadata['format'] != 'sft_local_adapter_adam_state_v1' or metadata['rank'] != 2
            or metadata['world_size'] != 6 or len(metadata['parameter_names']) != 100
            or len(records) != 400 or any(r['distributed'] for r in records.values())):
        raise ValueError('Original replicated100adapter/400state metadata required')
    tensors = load(path.read_bytes())
    if tensors.keys() != records.keys():
        raise ValueError('RAM payload keys differ from actual update17 metadata')
    for name, tensor in tensors.items():
        if (not torch.isfinite(tensor).all() or list(tensor.shape) != records[name]['local_shape']
                or str(tensor.dtype) != records[name]['dtype']
                or hashlib.sha256(tensor.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()
                   != records[name]['sha256']):
            raise ValueError('RAM payload differs from actual finite update17 state')
    if {float(v) for k,v in tensors.items() if k.endswith('_step')} != {17.0}:
        raise ValueError('Actual Adam update17 required')
    return 'candidate', path, metadata_path, metadata


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ram-fd', type=int, required=True)
    p.add_argument('--metadata', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    endpoint = ram_endpoint(a.ram_fd, a.metadata)
    path = HERE/'research/sft_mfu_20261013/quality_score.py'
    spec = importlib.util.spec_from_file_location('small_sft62_original_quality', path)
    scorer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scorer)
    original_endpoint = scorer.endpoint
    scorer.endpoint = lambda value: endpoint if value == 'candidate=anonymous-RAM-update17' else original_endpoint(value)
    scorer.run(['control='+str(CONTROL), 'candidate=anonymous-RAM-update17'], a.output)
    report = json.loads((a.output/'quality.json').read_text())
    report['candidate_storage'] = dict(kind='sealed anonymous memfd', model_binary_disk_exports=0,
        actual_update17_metadata=str(a.metadata), all400_tensor_hashes_verified=True,
        wrapper_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (a.output/'quality.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
