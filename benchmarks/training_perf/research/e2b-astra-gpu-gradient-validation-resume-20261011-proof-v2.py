"""CPU stdlib source/ordering proof; deliberately no framework or tensor fixture imports."""
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import resource
import struct
import textwrap
from types import SimpleNamespace

resource.setrlimit(resource.RLIMIT_AS, (512*2**20, 512*2**20))
resource.setrlimit(resource.RLIMIT_CPU, (120, 120))
HERE = Path(__file__).resolve().parent
PREFIX = 'e2b-astra-gpu-gradient-validation-resume-20261011'
candidate = HERE / (PREFIX + '-candidate-v2.py')
spec = importlib.util.spec_from_file_location('candidate', candidate)
c = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c)
source_path = HERE.parent / 'sft.py'
source = source_path.read_text()
changed = c.fork_source(source)
assert c.inverse_source(changed) == source


class Tensor:
    def __init__(self, values, owner, byte_view=False):
        self.values, self.owner, self.byte_view = list(values), owner, byte_view
    def make(self, values):
        return Tensor(values, self.owner)
    def detach(self):
        return self
    def contiguous(self):
        return self
    def double(self):
        self.owner.norm_events.append(('double', tuple(self.values)))
        return self
    def square(self):
        return self.make([x*x for x in self.values])
    def sum(self):
        return self.make([sum(self.values)])
    def all(self):
        return self.make([all(self.values)])
    def any(self):
        return self.make([any(self.values)])
    def ne(self, x):
        return self.make([v != x for v in self.values])
    def view(self, dtype):
        assert dtype == 'uint8'
        return Tensor(struct.pack('<'+'f'*len(self.values), *self.values), self.owner, True)
    def reshape(self, size):
        assert size == -1
        return self
    def cpu(self):
        self.owner.cpu_transfers += 1
        return self
    def numpy(self):
        return self
    def tobytes(self):
        assert self.byte_view
        return bytes(self.values)
    def tolist(self):
        return list(self.values)
    def __bool__(self):
        self.owner.cpu_transfers += 1
        assert len(self.values) == 1
        return bool(self.values[0])
    def __iadd__(self, other):
        assert len(self.values) == len(other.values) == 1
        self.owner.norm_events.append(('add', other.values[0]))
        self.values[0] += other.values[0]
        return self


class Torch:
    float64, uint8 = 'float64', 'uint8'
    def __init__(self):
        self.cpu_transfers, self.norm_events = 0, []
    def zeros(self, shape, dtype, device):
        assert shape == () and dtype == 'float64'
        return Tensor([0.], self)
    def isfinite(self, t):
        return Tensor([math.isfinite(x) for x in t.values], self)
    def stack(self, parts):
        return Tensor([p.values[0] for p in parts], self)
    def cat(self, parts):
        assert all(p.byte_view for p in parts)
        return Tensor([x for p in parts for x in p.values], self, True)


def run(block, values, repetition, trajectory=True):
    torch = Torch()
    env = dict(torch=torch, hashlib=hashlib, device='synthetic_cpu',
               args=SimpleNamespace(trajectory=trajectory), repetition=repetition,
               parameters=[SimpleNamespace(grad=None if v is None else Tensor(v, torch)) for v in values],
               parameter_names=['lora_A.weight' if i % 2 == 0 else 'lora_B.weight' for i in range(len(values))])
    error = None
    try:
        exec(textwrap.dedent(block), env)
    except RuntimeError as e:
        error = str(e)
    return dict(error=error, norm=env['norm_squared'].values[0], events=torch.norm_events,
                count=env['nonzero_a_gradients'], digest=env['gradients'].hexdigest(),
                saved={k:v.values for k,v in env['saved_gradients'].items()}, transfers=torch.cpu_transfers)


checks = []
for name, values, rep, trajectory in [
    ('warmup', [[0.,-0.,2.],[-1.,.5],[0.,0.]], 0, True),
    ('update1_saved_gradients', [[0.,-0.,2.],[-1.,.5],[0.,0.]], 1, True),
    ('update2_nonzero_A', [[2**-20,-2**20],[.125],[0.]], 2, True),
    ('nontrajectory', [[.25],[-.5]], 2, False),
    ('nonfinite', [[.25],[float('inf')]], 2, True),
    ('missing', [[.25],None], 2, True),
]:
    native, candidate_result = [run(block, values, rep, trajectory) for block in (c.BEFORE,c.AFTER)]
    assert native['error'] == candidate_result['error']
    if native['error'] is None:
        for field in ('norm','events','count','digest','saved'):
            assert native[field] == candidate_result[field], (name, field)
    checks.append(dict(name=name, pass_=True, error=native['error'], native_host_reads=native['transfers'], candidate_host_reads=candidate_result['transfers']))
assert changed[changed.index('        if args.model == "31b":', changed.index(c.AFTER)):] == source[source.index('        if args.model == "31b":', source.index(c.BEFORE)):]
result=dict(status='SOURCE_INVERSE_AND_SYNTHETIC_ORDERING_PASS_NOT_GPU_QUALIFIED',
            source=str(source_path),source_sha256=hashlib.sha256(source.encode()).hexdigest(),
            candidate_source=str(candidate),candidate_sha256=hashlib.sha256(candidate.read_bytes()).hexdigest(),
            rendered_source_sha256=hashlib.sha256(changed.encode()).hexdigest(),whole_source_inverse_equal=True,
            norm_order_and_reduction_statements_unchanged=True,clip_and_remaining_source_unchanged=True,
            every_update_hash_preserved=True,update1_gradient_export_preserved=True,checks=checks,
            synthetic_only=True,actual_framework_validation=False,actual_speedup=None,
            required_next='Root route integration/admission and bounded matched GPU targeted regression before performance promotion',
            payload_reads=0,framework_imports=0,GPU_calls=0,automatic_promotion=False)
(HERE/(PREFIX+'-source-proof-v2.json')).write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
