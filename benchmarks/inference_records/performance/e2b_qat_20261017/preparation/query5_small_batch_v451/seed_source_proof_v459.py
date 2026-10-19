"""Execute exact native seed setters on CPU fixtures; no Torch/CUDA imports."""
import ast
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace as N

HERE = Path(__file__).parent


def method(filename, name):
    tree = ast.parse((HERE / filename).read_text())
    node = next(n for cls in tree.body if isinstance(cls, ast.ClassDef)
                for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == name)
    module = ast.Module(body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0), node], type_ignores=[])
    namespace = dict(NO_LOGPROBS=-1)
    exec(compile(ast.fix_missing_locations(module), filename, 'exec'), namespace)
    return namespace[name]


arrays = ('temperature', 'top_p', 'top_k', 'min_p', 'seeds')
state = N(**{name:N(np=[None]*24) for name in arrays}, seeds_set=[False]*24,
          vocab_size=262144, num_logprobs=[None]*24)
params = N(temperature=.2, top_p=.95, top_k=-1, min_p=0., seed=42, logprobs=None)
add = method('native_states.py', 'add_request')
for index in range(24):
    add(state, index, params)
assert state.seeds.np == [42]*24 and all(state.seeds_set) and params.seed == 42
calls = []


class Buffer:
    def __init__(self, name): self.name = name
    def __getitem__(self, key): return Buffer((self.name, key.start, key.stop))
    def copy_(self, value): calls.append(('copy', self.name, value))
    def fill_(self, value): calls.append(('fill', self.name, value))


draft = N(temperature=Buffer('temperature'), seeds=Buffer('seeds'), idx_mapping=Buffer('mapping'))
temp, seeds, mapping = object(), object(), object()
copy = method('native_speculator.py', '_copy_request_inputs')
copy(draft, 24, mapping, temp, seeds)
assert calls == [('copy','temperature',temp),('copy','seeds',seeds),
                 ('copy',('mapping',None,24),mapping),('fill',('mapping',24,None),-1)]
files = ['native_states.py','native_speculator.py','native_rejection_sampler.py',
         'native_rejection_sampler_utils.py','native_gumbel.py']
result = dict(passed=True, explicit42_retained_in_all24_request_slots=True,
    drafter_copies_seeds_unchanged=True, padded_mapping_invalidated=True,
    source_sha256={name:hashlib.sha256((HERE/name).read_bytes()).hexdigest() for name in files},
    scope='Exact native Python methods executed on CPU fixtures. The captured standard verifier '
          'and Gumbel source consume per-request seeds and positions, with a fixed draft noise salt. '
          'This does not prove actual GPU seeds, positions, logits or reproducibility. Native-run '
          'output differences remain unexplained; do not attribute the model parity failure '
          'to ignored seed or to the candidate without runtime evidence.')
(HERE / 'CPU_native_seed_review_v459.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(dict(passed=True,actual_GPU_state_proven=False)))
