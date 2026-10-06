"""Record tensor-free capture accounting before the unchanged V2 budget guard."""
import ast
import copy
import hashlib
import inspect
from pathlib import Path
import textwrap

import attention_inner_FW_VJP_cuda_graph_v2 as previous

base = previous.previous
base.require(hashlib.sha256(Path(previous.__file__).read_bytes()).hexdigest() ==
    '102ca65c1848b69b8cefefb5e1c16987846d4df59c138a2ce9fd13f31b816c0d', 'Exact sealed graph V2 required')
_original_tree = ast.parse(textwrap.dedent(inspect.getsource(base.SingleInnerGraph._capture)))
_tree = copy.deepcopy(_original_tree)
_body = _tree.body[0].body[-1].body
_readouts = [node for node in _body if isinstance(node, ast.Assign)
    and ast.unparse(node.targets[0]) == 'self.readout']
_guards = [node for node in _body if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
    and ast.unparse(node.value) == "require(retained + result_bytes <= MAX_RETAINED_AND_RESULT_BYTES, 'Actual private pool/static/fresh result256MiB cap exceeded')"]
base.require(len(_readouts) == len(_guards) == 1 and _body[-1] is _readouts[0], 'Exact original capture accounting/guard boundary required')
_body.remove(_readouts[0]); _at = _body.index(_guards[0])
_body[_at:_at] = [_readouts[0], ast.parse('self._publish_accounting()').body[0]]
_scope = dict(base.__dict__)
exec(compile(ast.fix_missing_locations(_tree), __file__, 'exec'), _scope)


def tensor_layouts(tensors, aliases=None):
    aliases, rows = {} if aliases is None else aliases, []
    for tensor in tensors:
        storage = tensor.untyped_storage()
        identity = (str(tensor.device), storage._cdata)
        alias = aliases.setdefault(identity, len(aliases))
        rows.append({'shape': list(tensor.shape), 'stride': list(tensor.stride()),
            'dtype': str(tensor.dtype), 'device': str(tensor.device),
            'storage_offset_elements': tensor.storage_offset(), 'storage_alias_index': alias,
            'logical_bytes': tensor.numel() * tensor.element_size(),
            'stride_extent_bytes': base.stride_storage_bytes(tuple(tensor.shape), tensor.stride(), tensor.element_size()),
            'storage_nbytes': storage.nbytes()})
    return rows


class SingleInnerGraph(previous.SingleInnerGraph):
    def __init__(self, *, enabled=previous.ENABLED_BY_DEFAULT, accounting_sink=None):
        base.require(accounting_sink is None or callable(accounting_sink), 'Optional tensor-free accounting sink must be callable')
        super().__init__(enabled=enabled)
        self._accounting_sink = accounting_sink
        self._last_pool_accounting = None

    def _pool_bytes(self, pool):
        rows = base.torch.cuda.memory_snapshot(mempool_id=pool, include_traces=False)
        base.require(all(tuple(row['segment_pool_id']) == tuple(pool) for row in rows), 'Actual private pool identity differs')
        states = {name: {'blocks': 0, 'bytes': 0, 'requested_bytes': 0}
            for name in ('active_allocated', 'active_awaiting_free', 'inactive')}
        for segment in rows:
            for block in segment['blocks']:
                state = states[block['state']]
                state['blocks'] += 1; state['bytes'] += block['size']; state['requested_bytes'] += block['requested_size']
        reserved = sum(row['total_size'] for row in rows)
        self._last_pool_accounting = {'pool_id': list(pool), 'segments': len(rows),
            'reserved_bytes': reserved, 'allocated_bytes': sum(row['allocated_size'] for row in rows),
            'active_bytes': sum(row['active_size'] for row in rows), 'block_states': states,
            'scope': 'Actual private-pool snapshot; reserved segment bytes include inactive replay-addressable allocator blocks.'}
        return reserved

    def _publish_accounting(self):
        cuda, device = base.torch.cuda, self._device
        free, total = cuda.mem_get_info(device)
        aliases = {}
        self.readout.update({'kind': 'attention_inner_graph_capture_accounting_v1',
            'stage': 'post_capture_synchronized_before_unchanged_budget_guard_and_cleanup',
            'private_pool': copy.deepcopy(self._last_pool_accounting),
            'static_layouts': tensor_layouts(self._static, aliases), 'result_layouts': tensor_layouts(self._results, aliases),
            'device_bytes': {'allocated_current': cuda.memory_allocated(device),
                'reserved_current': cuda.memory_reserved(device), 'allocated_peak': cuda.max_memory_allocated(device),
                'reserved_peak': cuda.max_memory_reserved(device), 'driver_free': free, 'driver_total': total},
            'retained_and_clone_cap_bytes': base.MAX_RETAINED_AND_RESULT_BYTES,
            'cap_would_pass': self.readout['retained_plus_one_result_clone_bytes'] <= base.MAX_RETAINED_AND_RESULT_BYTES,
            'raw_addresses_or_payloads': False, 'optimizer_steps': 0})
        if self._accounting_sink is not None: self._accounting_sink(copy.deepcopy(self.readout))

    def _capture(self, inputs, *args):
        with base.torch.cuda.device(inputs[0].device):
            self._bound_execution_stream = base.torch.cuda.current_stream(inputs[0].device)
            return _scope['_capture'](self, inputs, *args)


ENABLED_BY_DEFAULT = previous.ENABLED_BY_DEFAULT
