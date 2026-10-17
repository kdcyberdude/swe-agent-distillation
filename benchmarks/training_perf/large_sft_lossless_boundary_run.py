"""Opt-in two-update storage pilot; all native training math stays unchanged."""
from contextlib import contextmanager
import inspect
import linecache
import os
from pathlib import Path
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_native_backward_kv_run as parent
    from . import large_sft_lossless_boundary as codec
except ImportError:
    import large_sft_native_backward_kv_run as parent
    import large_sft_lossless_boundary as codec

base = parent.parent.base
ROWS = []
BEFORE = '        with torch.autograd.graph.save_on_cpu(pin_memory=True):\n'
AFTER = '        with _compressed_boundary(torch,weights,start):\n'


@contextmanager
def boundary(torch,weights,start):
    row = dict(layer=start,pack_calls=0,unpack_calls=0,roundtrip_checked=False)
    ROWS.append(row)
    def pack(value):
        assert row['pack_calls'] == 0
        assert value.device.type == 'cuda' and value.dtype == torch.bfloat16
        assert value.ndim == 3 and value.shape[0] == 1 and value.shape[-1] == 5376
        assert value.is_contiguous()
        version = value._version
        encoded,metadata = codec.encode(torch,value)
        restored = codec.decode(torch,encoded,metadata)
        assert torch.equal(restored.view(torch.int16),value.view(torch.int16)), 'Every checkpoint root must roundtrip bitwise'
        del restored
        host = torch.empty_like(encoded,device='cpu',pin_memory=True)
        host.copy_(encoded,non_blocking=False)
        assert value._version == version
        row.update(pack_calls=1,roundtrip_checked=True,raw_bytes=value.numel()*2,
            stored_bytes=encoded.numel(),metadata=metadata,original_strides=list(value.stride()),
            input_unmutated=True)
        return value.device,host,metadata
    def unpack(saved):
        device,host,metadata = saved
        row['unpack_calls'] += 1
        assert row['unpack_calls'] == 1
        return codec.decode(torch,host.to(device=device,non_blocking=True),metadata)
    with torch.autograd.graph.saved_tensors_hooks(pack,unpack):
        yield


def transform(source):
    assert source.count(BEFORE) == 1
    changed = source.replace(BEFORE,AFTER,1)
    assert changed.replace(AFTER,BEFORE,1) == source
    return changed


def scheduler(module):
    group1 = parent.parent.parent.parent
    selected = group1.scheduler(module)
    function = selected.checkpoint_function
    source = transform(inspect.getsource(function))
    filename = __file__+':checkpoint_storage'
    linecache.cache[filename] = (len(source),None,source.splitlines(True),filename)
    namespace = {**function.__globals__,'_compressed_boundary':boundary}
    exec(compile(source,filename,'exec'),namespace)
    selected.checkpoint_function = namespace[function.__name__]
    return selected


def make_run(*args):
    heterogeneous = parent.parent.parent
    group1 = SimpleNamespace(**{**vars(heterogeneous.parent),'scheduler':scheduler})
    selected = SimpleNamespace(**{**vars(heterogeneous),'parent':group1})
    function = FunctionType(parent.make_run.__code__,{**parent.make_run.__globals__,'parent':selected},
        'make_run',parent.make_run.__defaults__)
    return function(*args)


def rank_main(plan,output):
    function = FunctionType(parent.rank_main.__code__,{**parent.rank_main.__globals__,'make_run':make_run},'rank_main')
    try:
        result = function(plan,output)
        assert [r['layer'] for r in ROWS] == list(range(60))*3
        assert all(r['roundtrip_checked'] and r['pack_calls']==r['unpack_calls']==1 for r in ROWS)
        return result
    finally:
        base.write(output/f'rank{os.environ["LOCAL_RANK"]}.lossless-boundary.json',dict(
            schema='large_sft_lossless_boundary_model_v1',rows=ROWS,arithmetic_changed=False,
            expected_root_pairs=180,all_root_bits_checked=bool(ROWS) and all(r['roundtrip_checked'] for r in ROWS),
            all_root_pairs_complete=len(ROWS)==180 and all(r['pack_calls']==r['unpack_calls']==1 for r in ROWS)))


def validate_plan(plan):
    parent.validate_plan(plan)
    assert plan['lossless_BF16_checkpoint_roots'] is True
    assert plan['verify_each_root_roundtrip'] is True
    reference = plan['upstream_two_update_identity']
    assert base.sha(reference['path']) == reference['sha256']
    control = base.read(reference['path'])
    assert control['total_state_tensors'] == 5280 and control['all_state_tensor_bytes_equal_control']
    for record in plan['lossless_storage_closed_screens']:
        assert base.sha(record['path']) == record['sha256']
        assert base.sha(record['receipt_path']) == record['receipt_sha256']
        receipt = base.read(record['receipt_path'])
        assert receipt['exit_code'] == 0 and receipt['reason'] == 'completed' and not receipt.get('timed_out')
        result = base.read(record['path'])
        assert result['passed'] and len(result['cases']) == 5
        assert all(case['all_BF16_bit_patterns_equal'] and case['input_unmutated'] for case in result['cases'])
        source = str(Path(codec.__file__).absolute())
        assert result['source_sha256'][source] == plan['source_sha256'][source] == base.sha(source)
        for path,digest in result['input_sha256'].items():assert base.sha(path) == digest
    assert {base.read(r['path'])['physical_gpu'] for r in plan['lossless_storage_closed_screens']} == {2,5}
    return plan


if __name__ == '__main__':
    group2 = parent.parent.parent.parent.group2
    main = FunctionType(group2.main.__code__,{**vars(group2),'rank_main':rank_main,
        'validate_plan':validate_plan,'__file__':__file__},'main')
    main()
