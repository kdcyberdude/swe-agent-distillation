"""Batch validation readbacks; preserve gradient bytes and original FP64 norm order."""
import hashlib
import inspect
import json
import linecache
from pathlib import Path
from types import SimpleNamespace

from small_sft62_sustained_worker import replace_exact

HERE = Path(__file__).resolve().parent
original = (HERE/'sft.py').read_text()
START = '        gradients = hashlib.sha256()\n'
END = '        if args.model == "31b":\n'
BLOCK = START+original.split(START,1)[1].split(END,1)[0]
reference = ('def native(torch,parameters,parameter_names,trajectory,repetition,device):\n'
    '    args = SimpleNamespace(trajectory=trajectory)\n'
    +''.join(line[4:]+'\n' for line in BLOCK.splitlines())
    +'    return gradients,norm_squared,saved_gradients,nonzero_a_gradients\n')
exec(compile(reference,__file__+':reference','exec'),globals())


def batched(torch,parameters,parameter_names,trajectory,repetition,device):
    values = []
    for p in parameters:
        if p.grad is None:raise RuntimeError('Missing adapter gradient')
        values.append(p.grad.to_local() if hasattr(p.grad,'to_local') else p.grad)
    finite,active = [],[]
    norm_squared = torch.zeros((),dtype=torch.float64,device=device)
    for index,g in enumerate(values):
        finite.append(torch.isfinite(g).all())
        if trajectory and 'lora_A' in parameter_names[index]:active.append(g.ne(0).any())
        # Keep each original conversion/reduction and the sequential FP64 adds.
        norm_squared += g.double().square().sum()
    flags = torch.stack(finite+active).cpu().tolist()
    if not all(flags[:len(values)]):raise RuntimeError('Nonfinite adapter gradient')
    nonzero_a_gradients = sum(flags[len(values):])
    cpu = torch.cat([g.detach().contiguous().view(torch.uint8).reshape(-1) for g in values]).cpu()
    gradients = hashlib.sha256(cpu.numpy().tobytes())
    saved_gradients = {}
    if repetition==1:
        offset = 0
        for index,g in enumerate(values):
            size = g.numel()*g.element_size()
            saved_gradients[f'parameter_{index}'] = cpu[offset:offset+size].clone().view(g.dtype).reshape(g.shape)
            offset += size
    return gradients,norm_squared,saved_gradients,nonzero_a_gradients


class Validation:
    def __init__(self):
        self.calls = self.audited_gradients = 0
        self.passed = False

    def __call__(self,torch,parameters,names,trajectory,repetition,device):
        if not self.passed:
            # Same actual already-computed gradients, no mutation; also check
            # the snapshot path outside the timed post-warm interval.
            before = native(torch,parameters,names,trajectory,1,device)
            after = batched(torch,parameters,names,trajectory,1,device)
            if (before[0].hexdigest()!=after[0].hexdigest() or not torch.equal(before[1],after[1])
                    or before[3]!=after[3] or before[2].keys()!=after[2].keys()
                    or any(not torch.equal(before[2][key],after[2][key]) for key in before[2])):
                raise ValueError('Exact actual-gradient hash/norm/count/snapshot identity required')
            self.audited_gradients = len(parameters)
            self.passed = True
            result = after if repetition==1 else (after[0],after[1],{},after[3])
        else:
            result = batched(torch,parameters,names,trajectory,repetition,device)
        self.calls += 1
        return result

    def write(self,output,rank):
        (output/f'rank{rank}.gradient-batch.json').write_text(json.dumps(dict(
            passed=self.passed,calls=self.calls,audited_gradients=self.audited_gradients,
            scope='Actual same-input warmup identity: original SHA256/raw gradient bytes, FP64 sequential norm, active-A count and all CPU snapshot tensors. All finite/nonzero/norm/clipping/frozen-base checks retained; only host transfers batched. No optimizer or training arithmetic change.'),indent=2)+'\n')


def transform(source):
    return replace_exact(source,[(BLOCK,
        '        gradients, norm_squared, saved_gradients, nonzero_a_gradients = _gradient_validation(\n'
        '            torch, parameters, parameter_names, args.trajectory, repetition, device)\n'),
        ('    if world > 1:\n        dist.destroy_process_group()\n',
         '    _gradient_validation.write(args.output,rank)\n    if world > 1:\n        dist.destroy_process_group()\n')])


def runner_source(source):
    return replace_exact(source,[('    runner.load = selected\n',
        '    runner.load = selected\n    _configure_gradient_validation(runner)\n')])


def install_runner(runner):
    original_load = runner.load
    def load(path,name):
        module = original_load(path,name)
        if path.name in ('sft.py','baseline32k-native-sft-loop-v1.py'):
            validation = Validation()
            source = transform(inspect.getsource(module.main))
            filename = str(path)+':batched-gradient-validation'
            linecache.cache[filename] = (len(source),None,source.splitlines(True),filename)
            scope = {**module.main.__globals__,'_gradient_validation':validation}
            exec(compile(source,filename,'exec'),scope)
            module.main = scope['main']
        return module
    runner.load = load
