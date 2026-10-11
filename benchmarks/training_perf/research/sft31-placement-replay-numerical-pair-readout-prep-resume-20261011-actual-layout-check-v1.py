"""Root-authorized JSON witness only; never stats or opens gradient payloads."""
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import stat
import time

HERE = Path(__file__).resolve().parent
PREFIX = 'sft31-placement-replay-numerical-pair-readout-prep-resume-20261011-'

def require(value, message):
    if not value:
        raise ValueError(message)

def main():
    require(os.sched_getaffinity(0) == {44} and os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU44/empty CUDA')
    require(all(os.environ.get(k) == '1' for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS')), 'Math1')
    resource.setrlimit(resource.RLIMIT_AS, (2**30, 2**30))
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('120s metadata cap')))
    signal.alarm(120)
    started = time.monotonic()
    total = 0
    alignment_path = HERE / (PREFIX + 'actual-metadata-alignment-v1.json')
    raw = alignment_path.read_bytes()
    total += len(raw)
    alignment_ref = dict(path=str(alignment_path), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
    alignment = json.loads(raw)
    require(alignment['passed'] and alignment['actual_tensor_bytes_read'] == 0, 'Previously checked metadata only')
    refs = [r for r in alignment['metadata_evidence'] if r['path'].endswith('.pre-reduction.json')]
    require(len(refs) == 12 and len({r['path'] for r in refs}) == 12, 'Exactly twelve pinned authorized JSON records')
    allowed = {r['path'] for r in refs}
    output = HERE / (PREFIX + 'actual-native-layout-witness-v1.json')
    def audit(event, args):
        if event == 'open' and isinstance(args[0], (str, bytes, os.PathLike)):
            path = os.fsdecode(args[0])
            mode = args[1]
            if isinstance(mode, str) and any(c in mode for c in ('w', 'a', 'x', '+')):
                require(path == str(output), 'Only owned witness write')
            elif path.startswith('/home/kd/Desktop/proj/gemma_swe/'):
                require(path in allowed, 'Only the twelve retained JSON records; no payload stat/read')
    import sys
    sys.addaudithook(audit)
    layouts = {}
    groups = {}
    fields = ('name', 'group_index', 'shape', 'stride', 'dtype', 'bytes', 'shard_dim', 'native_padded_copy_shape', 'native_reduce_input_element_offset', 'native_reduce_output_element_offset', 'native_padded_input_numel', 'sharded_size', 'sharded_stride')
    expected = dict(backend='nccl', orig_dtype='torch.bfloat16', reduce_dtype='torch.bfloat16', gradient_divide_factor=None, force_sum_reduction_for_comms=False, predivide_factor=None, postdivide_factor=None, reduce_scatter_op='RedOpType.AVG', all_reduce_op='RedOpType.AVG', torch_version='2.13.0+cu130', CUDA_build_version='13.0', NCCL_version=[2, 29, 7], rank_order=list(range(6)), all_reduce_group=None, all_reduce_grads=True, partial_reduce_output_absent=True)
    for ref in refs:
        path = Path(ref['path'])
        require(path.is_absolute() and path.resolve() == path and path.suffix == '.json' and not path.is_symlink(), 'Canonical JSON')
        before = path.stat()
        identity = (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
        require(stat.S_ISREG(before.st_mode) and before.st_size == ref['bytes'] <= 2*2**20 and total + before.st_size <= 32*2**20, 'Pinned stat cap before read')
        with path.open('rb') as handle:
            fd = os.fstat(handle.fileno())
            require((fd.st_dev, fd.st_ino, fd.st_size, fd.st_mtime_ns) == identity, 'FD/path identity')
            raw = handle.read(before.st_size + 1)
            end = os.fstat(handle.fileno())
        after = path.stat()
        require(len(raw) == before.st_size and (end.st_dev, end.st_ino, end.st_size, end.st_mtime_ns) == identity and (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns) == identity and hashlib.sha256(raw).hexdigest() == ref['sha256'], 'Exact retained metadata bytes')
        total += len(raw)
        record = json.loads(raw)
        current = [{k: row[k] for k in fields} for row in record['tensors']]
        key = record['arm'] + ':' + str(record['rank'])
        require(key not in layouts, 'Unique arm/rank native descriptor')
        layouts[key] = current
        groups[key] = record['groups']
        require([r['name'] for r in current] == record['parameter_names'] or set(r['name'] for r in current) == set(record['parameter_names']), 'Native traversal joined to original parameter names')
        require(len(record['groups']) == 60 and len(current) == 220, 'Actual60 groups/220 names')
        for group in record['groups']:
            require(all(group[k] == v for k, v in expected.items()) and set(group['incoming_dtypes']) == {'torch.bfloat16'}, 'Actual every-group BF16 AVG runtime descriptors')
    result = dict(schema='sft31_actual_pair_native_gradient_layout_witness_v1', passed=True, alignment=alignment_ref, capture_metadata_refs=refs, example_joins=alignment['example_joins'], producer_payload_refs=alignment['producer_payload_refs'], native_layout_scope='Each arm/rank retains its own native traversal/stride/shard layout; cross-example matching names, shape and dtype are proved by the pinned alignment.', named_native_layout_by_arm_rank=layouts, native_group_descriptors_by_arm_rank=groups, native_reduction_expected=expected, physical_safetensors_header_or_data_offsets_inspected=False, physical_payload_offsets_unknown=True, payload_stat_or_hash_or_bytes=0, numerical_and_all_qualification_held=alignment['qualification'], metadata_bytes_read=total, elapsed_seconds=time.monotonic()-started, RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    encoded = (json.dumps(result, separators=(',', ':'), allow_nan=False) + '\n').encode()
    require(len(encoded) <= 2*2**20, 'Bounded2MiB metadata witness')
    with output.open('x') as handle:
        handle.write(encoded.decode())
    signal.alarm(0)
    print(json.dumps(dict(passed=True, arm_rank_layouts=len(layouts), metadata_bytes_read=total, payload_bytes_read=0)))

if __name__ == '__main__':
    main()
