"""Default-off one-file endpoint scanner; stdlib only, 64MiB input cap per stage."""
import argparse
from array import array
import hashlib
import json
import math
from pathlib import Path
import resource
import signal
import struct
import sys

HERE = Path(__file__).resolve().parent
PREFIX = 'e2b-astra-25pct-sustained-resume-20261011'
LIMIT = 64 * 2**20


def require(value, message):
    if not value:
        raise ValueError(message)


def scan(stream, size, metadata, kind):
    """Read each retained byte once; never import a tensor or numerical framework."""
    require(0 < size <= LIMIT, 'One-file64MiB bound')
    prefix = stream.read(8)
    require(len(prefix) == 8, 'Safetensors header prefix')
    header_size = int.from_bytes(prefix, 'little')
    require(0 < header_size <= 2**20 and header_size + 8 <= size, 'Bounded safetensors header')
    encoded = stream.read(header_size)
    require(len(encoded) == header_size, 'Complete header')
    header = json.loads(encoded)
    require('__metadata__' not in header or isinstance(header['__metadata__'], dict), 'Header metadata')
    header.pop('__metadata__', None)
    names = metadata['parameter_names']
    require(len(names) == len(set(names)) == 100 and all('lora_' in name for name in names), 'Original100 named adapters')
    expected = metadata['tensors'] if kind == 'rank' else {name: metadata['tensors'][f'parameter_{i}'] for i, name in enumerate(names)}
    require(set(header) == set(expected) and len(header) == (400 if kind == 'rank' else 100), 'Complete endpoint tensor inventory')
    file_hash = hashlib.sha256(prefix + encoded)
    cursor, adapters, adam_steps = 0, {}, 0
    for key, record in sorted(header.items(), key=lambda item: item[1]['data_offsets'][0]):
        source = expected[key]
        dtype = record['dtype']
        width = {'BF16': 2, 'F32': 4}.get(dtype)
        require(width is not None and record['shape'] == source['local_shape'] == source['global_shape']
                and source['distributed'] is False
                and source['dtype'] == {'BF16': 'torch.bfloat16', 'F32': 'torch.float32'}[dtype], 'Original dense BF16/FP32 endpoint geometry')
        begin, end = record['data_offsets']
        require(begin == cursor and end - begin == math.prod(record['shape']) * width and end >= begin, 'Contiguous exact tensor offsets')
        remaining = end - begin
        tensor_hash = hashlib.sha256()
        scalar = b''
        while remaining:
            chunk = stream.read(min(1 << 20, remaining))
            require(chunk and len(chunk) % width == 0, 'Complete aligned tensor stream')
            remaining -= len(chunk)
            file_hash.update(chunk)
            tensor_hash.update(chunk)
            values = array('H' if width == 2 else 'I')
            values.frombytes(chunk)
            if sys.byteorder != 'little':
                values.byteswap()
            exponent = 0x7F80 if width == 2 else 0x7F800000
            require(all(value & exponent != exponent for value in values), 'Nonfinite endpoint tensor: ' + key)
            if key.startswith('optimizer_') and key.endswith('_step'):
                scalar += chunk
        if kind == 'rank' and key.startswith('optimizer_') and key.endswith('_step'):
            require(dtype == 'F32' and record['shape'] == [] and len(scalar) == 4
                    and struct.unpack('<f', scalar)[0] == 432.0, 'Actual saved Adam scalar must equal432')
            adam_steps += 1
        if kind == 'full' or key.startswith('parameter_'):
            name = key if kind == 'full' else source['parameter_name']
            require(name in names and name not in adapters, 'Unique adapter payload mapping')
            adapters[name] = dict(sha256=tensor_hash.hexdigest(), shape=record['shape'], dtype=dtype, bytes=end-begin)
        cursor = end
    require(cursor + header_size + 8 == size and stream.read(1) == b'', 'Full file covered exactly once')
    require(len(adapters) == 100 and adam_steps == (100 if kind == 'rank' else 0), 'All100 adapter/Adam scalars scanned')
    return dict(kind=kind, file_sha256=file_hash.hexdigest(), bytes_read=size, finite=True,
                adam432_scalars=adam_steps, adapters=adapters, quality_qualified=False, automatic_promotion=False)


def join(records):
    require(len(records) == 7 and sorted(r['rank'] for r in records if r['kind'] == 'rank') == list(range(6))
            and sum(r['kind'] == 'full' for r in records) == 1, 'Exactly six ranks plus full adapter endpoint')
    full = next(r for r in records if r['kind'] == 'full')
    require(all(r['finite'] is True and (r['kind'] == 'full' or r['adam432_scalars'] == 100)
                and r['adapters'] == full['adapters'] for r in records), 'All-rank/full adapter payload identity and finite Adam432')
    rank_hashes = {r['file_sha256'] for r in records if r['kind'] == 'rank'}
    # Full file hashes can differ with header ordering; adapter hashes are the
    # qualified equality here. Adam-state equality is not implied by finiteness.
    return dict(status='ALL_SIX_FINITE_ADAM432_AND_FULL_ADAPTER_IDENTITY_PASS', endpoint_payload_finite_pass=True,
                saved_Adam432_scalars=600, rank_file_hashes_diagnostic=sorted(rank_hashes),
                endpoint_quality_qualified=False, absolute_numerics_qualified=False, goal_complete=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"status":"DEFAULT_OFF","framework_imports":0,"tensor_payload_reads":0}')
        return
    resource.setrlimit(resource.RLIMIT_AS, (2**30, 2**30))
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Endpoint180-second stage')))
    signal.alarm(180)
    require(args.plan is not None and args.plan.parent.resolve() == HERE
            and args.plan.name in [PREFIX + f'-endpoint-{role}-admitted-v1.json' for role in ['full'] + [f'rank{r}' for r in range(6)]], 'Exact separately admitted endpoint stage')
    encoded = args.plan.read_bytes()
    plan = json.loads(encoded)
    require(plan['default_off'] is False and plan['dispatch_allowed'] is True, 'Explicit root endpoint admission')
    require(plan['scanner_sha256'] == hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), 'Exact endpoint scanner source')
    require(not args.output.exists(), 'Fresh endpoint result')
    gate_raw = Path(plan['count_reader']['path']).read_bytes()
    require(hashlib.sha256(gate_raw).hexdigest() == plan['count_reader']['sha256'], 'Closed count/cleanup reader pin')
    gate = json.loads(gate_raw)
    require(gate['status'] == 'SUSTAINED_COUNTS_ENDPOINT_METADATA_CLEANUP_PASS_PAYLOAD_QUALITY_HELD', 'Actual count/cleanup prerequisites')
    metadata_raw = Path(plan['metadata']['path']).read_bytes()
    require(hashlib.sha256(metadata_raw).hexdigest() == plan['metadata']['sha256'], 'Exact endpoint metadata')
    metadata = json.loads(metadata_raw)
    require(metadata['rank'] == plan['rank'] and metadata['world_size'] == 6, 'Exact original endpoint rank')
    require(plan['kind'] in ('rank', 'full') and plan['rank'] in range(6)
            and (plan['kind'] != 'full' or plan['rank'] == 0), 'Exact endpoint role')
    payload = Path(plan['payload']['path'])
    require(payload.name == ('adapters.full.safetensors' if plan['kind'] == 'full' else f"rank{plan['rank']}.training-state.safetensors"), 'Endpoint payload role')
    before = payload.stat()
    identity = dict(device=before.st_dev,inode=before.st_ino,size=before.st_size,mtime_ns=before.st_mtime_ns)
    require(identity == plan['payload']['closed_file_identity'], 'Root-bound closed endpoint file identity')
    size = before.st_size
    require(size + len(encoded) + len(gate_raw) + len(metadata_raw) <= LIMIT, '64MiB total endpoint stage read budget')
    with payload.open('rb') as stream:
        result = scan(stream, size, metadata, plan['kind'])
    after = payload.stat()
    require(dict(device=after.st_dev,inode=after.st_ino,size=after.st_size,mtime_ns=after.st_mtime_ns) == identity,
            'Endpoint changed during the one-pass read')
    if plan['payload'].get('sha256') is not None:
        require(result['file_sha256'] == plan['payload']['sha256'], 'Exact retained payload hash')
    result.update(rank=plan['rank'], count_reader=plan['count_reader'], payload=plan['payload'])
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
