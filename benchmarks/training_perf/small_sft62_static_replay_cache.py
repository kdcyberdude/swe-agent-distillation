"""Actual loss-mask replay support for KV-shared MLPs; full dense VJPs retained."""
from collections import deque
from contextlib import contextmanager
import inspect
import json
import os
from pathlib import Path
from types import FunctionType,SimpleNamespace

import small_sft_compressed_mlp_scratch_cache as current
import small_sft_compressed_mlp_scratch as scratch

HERE = Path(__file__).parent
PARTNERS = {0:2,1:3,2:0,3:1,4:5,5:4}


class Support:
    def __init__(self,examples,rank):
        self.examples,self.rank = examples,rank
        self.pending = None
        self.flag = None
        self.indices = {}
        self.calls = self.checked_coordinates = 0
        self.layers = set()

    def span(self,rows):
        own = self.examples[self.rank]
        if self.rank in (2,3,4):
            if rows != len(own['input_ids'])-12288: raise ValueError('Original source MLP head required')
            return self.rank,0
        if rows == len(own['input_ids']): return self.rank,0
        if rows == 12288:
            peer = PARTNERS[self.rank]
            return peer,len(self.examples[peer]['input_ids'])-12288
        raise ValueError('Original own or peer MLP invocation required')

    def begin(self,layer,rows,chunk):
        if self.pending is not None or not 15<=layer<35: raise ValueError('One original KV-shared MLP invocation required')
        document,offset = self.span(rows)
        example = self.examples[document]
        first,last = example['loss_start']-1,len(example['input_ids'])-1
        intervals = []
        for start in range(0,rows,chunk):
            n = min(chunk,rows-start)
            a,b = max(0,min(n,first-offset-start)),max(0,min(n,last-offset-start))
            intervals.append((n,a,b))
        self.pending = deque(intervals)
        self.layers.add(layer)

    def fixed_indices(self,torch,x,incoming):
        if not self.pending: raise ValueError('Every original wide chunk needs one declared support interval')
        rows,a,b = self.pending.popleft()
        if x.shape != incoming.shape or x.shape[1] != rows: raise ValueError('Original whole-chunk geometry required')
        if self.flag is None: self.flag = torch.zeros((),device=incoming.device,dtype=torch.bool)
        # Device reductions are consumed only at closure. No hot-path item(),
        # nonzero(), host copy or fence. Unexpected support rejects the run.
        for lo,hi in ((0,a),(b,rows)):
            if lo<hi:
                self.flag.logical_or_(incoming[:,lo:hi].ne(0).any())
                self.checked_coordinates += (hi-lo)*incoming.shape[-1]
        key = (str(incoming.device),a,b)
        if key not in self.indices: self.indices[key] = torch.arange(a,b,device=incoming.device,dtype=torch.long)
        self.calls += 1
        return self.indices[key]

    def end(self):
        if self.pending is None or self.pending: raise ValueError('All original full wide chunks must be consumed')
        self.pending = None

    def verify(self):
        if self.pending is not None or self.flag is None or bool(self.flag.item()):
            raise ValueError('A gradient outside actual loss-mask support invalidates static replay')
        return dict(passed=True,calls=self.calls,checked_outside_support_coordinates=self.checked_coordinates,
            layers=sorted(self.layers),hot_host_reads=0,full_three_gradient_GEMMs_retained=True,
            scope='Only frozen gate/up replay support is predeclared from actual shifted loss positions in KV-shared layers15-34. Every outside-support incoming BF16 coordinate checked exactly for zero on device; flag read after training, no gradient/product/context pruning.')


def fixed_scratch(policy):
    source = inspect.getsource(scratch.input_vjp)
    before = 'indices = incoming.ne(0).any(dim=-1).reshape(-1).nonzero().flatten()'
    after = 'indices = _fixed_indices(torch,x,incoming)'
    if source.count(before) != 1: raise ValueError('Original replay selector seam changed')
    changed = source.replace(before,after,1)
    if changed.replace(after,before,1) != source: raise ValueError('Replay selector inverse failed')
    scope = dict(vars(scratch),_fixed_indices=policy.fixed_indices)
    exec(compile(changed,__file__+':scratch','exec'),scope)
    return scope['input_vjp']


def build(policy):
    parent = current.build()
    original = parent.ForwardCache.vjp_parts
    def vjp(cache,torch,fast,module,inputs,incoming,chunk):
        if module.gate_proj.weight.shape[0] != 12288:
            return original(cache,torch,fast,module,inputs,incoming,chunk)
        config = module.config
        if (config.num_hidden_layers != 35 or config.num_kv_shared_layers != 20
                or not config.use_double_wide_mlp or config.enable_moe_block):
            raise ValueError('Original KV-shared, frozen positionwise wide MLP contract required')
        policy.begin(parent.schedule_layers[module],inputs.shape[1],chunk)
        result = original(cache,torch,fast,module,inputs,incoming,chunk)
        policy.end()
        return result
    parent.ForwardCache.vjp_parts = vjp
    parent._configure_math = FunctionType(current.configure_math.__code__,
        {**vars(current),'scratch':SimpleNamespace(input_vjp=fixed_scratch(policy))})
    return parent


@contextmanager
def binding(torch,gemma,**kwargs):
    fixture = json.loads((HERE/'research/e2b-sft-32k-context-resume-20261011-long-e2b-v1.json').read_text())
    examples = fixture['examples']
    if ([len(e['input_ids']) for e in examples] != [32140,32101,32212,32142,32078,32157]
            or fixture['global_target_tokens'] != 2027):
        raise ValueError('Original actual natural32K examples and supervised targets required')
    policy = Support(examples,int(os.environ['LOCAL_RANK']))
    function = FunctionType(current.binding.__wrapped__.__code__,
        {**current.binding.__wrapped__.__globals__,'build':lambda:build(policy)})
    with contextmanager(function)(torch,gemma,**kwargs) as state:
        yield state
    proof = policy.verify()
    if proof['layers'] != list(range(15,35)): raise ValueError('All twenty actual wide shared-KV layers required')
    state['static_replay_support'] = proof
    if kwargs.get('output') is not None:
        (Path(kwargs['output'])/f'rank{policy.rank}.static-replay.json').write_text(json.dumps(proof,indent=2)+'\n')
