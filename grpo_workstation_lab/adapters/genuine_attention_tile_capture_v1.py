"""Private read-only capture of real attention inputs/output, bounded400MiB CPU."""

import hashlib
from types import FunctionType, MethodType

import torch

MAX_TENSOR_BYTES = 400 * 2**20


def tensor_hash(tensor):
    physical = tensor.transpose(1, 2).contiguous().view(torch.uint8)
    return hashlib.sha256(memoryview(physical.numpy())).hexdigest()


def file_hash(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''):
            value.update(block)
    return value.hexdigest()


class ActualAttentionTileCapture:
    def __init__(self, query_position=13922, query_chunk=1024, sequence_tokens=14657):
        self.query_position, self.query_chunk, self.sequence_tokens = query_position, query_chunk, sequence_tokens
        self.arm, self.full_tile, self.records = None, True, {}

    def begin(self, arm, full_tile):
        self.arm, self.full_tile = arm, full_tile
        self.records[arm] = []

    def call(self, backend, module, query, key, value, mask, **kwargs):
        result, weights = backend(module, query, key, value, mask, **kwargs)
        if self.arm is None:
            return result, weights
        layer = module.layer_idx
        expected = {0: (256, 16, 1024), 5: (512, 4, None)}
        dim, heads, window = expected[layer]
        if (query.shape != (1, 32, self.sequence_tokens, dim)
                or key.shape != (1, heads, self.sequence_tokens, dim) or value.shape != key.shape
                or query.dtype != key.dtype or key.dtype != value.dtype or query.dtype != torch.bfloat16
                or module.sliding_window != window or kwargs.get('scaling') != 1.0):
            raise ValueError('Exact actual Gemma4 layer0/5 attention geometry required')
        tile_start = self.query_position // self.query_chunk * self.query_chunk
        tile_end = min(tile_start+self.query_chunk, self.sequence_tokens)
        q_start, q_end = (tile_start, tile_end) if self.full_tile else (self.query_position, self.query_position+1)
        k_start = 0 if window is None else max(0, tile_start-window+1)
        slices = {'query':query[:, :, q_start:q_end], 'key':key[:, :, k_start:tile_end],
                  'value':value[:, :, k_start:tile_end], 'output':result[:, q_start:q_end].transpose(1, 2)}
        record = {'arm':self.arm, 'layer_idx':layer, 'head_dim':dim,'window':window,'scaling':1.0,
            'query_position':self.query_position,'tile_query_range':[tile_start,tile_end],
            'captured_query_range':[q_start,q_end],'KV_range':[k_start,tile_end],
            'sequence_tokens':self.sequence_tokens,'full_query_tile_captured':self.full_tile,
            'original_strides':{name:list(t.stride()) for name,t in slices.items()},
            'original_storage_offsets':{name:t.storage_offset() for name,t in slices.items()},
            'original_data_ptr_mod256':{name:t.data_ptr()%256 for name,t in slices.items()},
            'tensors':{name:t.detach().to('cpu',copy=True) for name,t in slices.items()}}
        record['tensor_sha256'] = {name:tensor_hash(t) for name,t in record['tensors'].items()}
        self.records[self.arm].append(record)
        if self.tensor_bytes() > MAX_TENSOR_BYTES:
            raise ValueError('Attention capture exceeded400MiB CPU tensor bound')
        return result, weights

    def tensor_bytes(self):
        return sum(t.numel()*t.element_size() for records in self.records.values()
                   for record in records for t in record['tensors'].values())

    def write_phase(self, path, provenance):
        records = self.records[self.arm]
        if sorted(record['layer_idx'] for record in records) != [0,5]:
            raise ValueError('Exactly actual layer0/5 must be captured once per phase')
        with path.open('xb') as stream:
            torch.save({'kind':'genuine_segment23_attention_capture_v1','arm':self.arm,
                        'provenance':provenance,'records':records,'tensor_bytes_all_phases':self.tensor_bytes()},stream)
        return {'path':str(path),'sha256':file_hash(path),'arm':self.arm,
                'tensor_bytes_all_phases':self.tensor_bytes()}

    def install(self, policy):
        capture = self
        for index in (0,5):
            attention = policy.text_model.layers[index].self_attn
            original = attention.forward.__func__
            registry = original.__globals__['ALL_ATTENTION_FUNCTIONS']
            class PrivateRegistry:
                def __init__(self, original_registry):
                    self.registry = original_registry
                def get_interface(self, name, fallback):
                    backend = self.registry.get_interface(name, fallback)
                    return lambda module,q,k,v,mask,**kwargs: capture.call(backend,module,q,k,v,mask,**kwargs)
            proxy = PrivateRegistry(registry)
            forward = FunctionType(original.__code__, {**original.__globals__,'ALL_ATTENTION_FUNCTIONS':proxy},
                                   original.__name__,original.__defaults__,original.__closure__)
            forward.__kwdefaults__ = original.__kwdefaults__
            attention.forward = MethodType(forward,attention)
        return policy
