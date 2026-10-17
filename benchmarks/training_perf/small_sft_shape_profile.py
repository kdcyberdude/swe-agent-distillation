"""Record operand shapes as CPU annotations without retaining tensor references."""
from collections import defaultdict
import torch
from torch.utils._python_dispatch import TorchDispatchMode


class ShapeScopes(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.counts = defaultdict(int)
        self.operations = {torch.ops.aten.mm.default: 'mm', torch.ops.aten.bmm.default: 'bmm',
                           torch.ops.aten.add.Tensor: 'add', torch.ops.aten.add_.Tensor: 'add_',
                           torch.ops.aten.mul.Tensor: 'mul'}

    def __torch_dispatch__(self, operation, types, args=(), kwargs=None):
        name = self.operations.get(operation)
        if name is None:
            return operation(*args, **(kwargs or {}))
        shapes = [str(list(value.shape)) if isinstance(value, torch.Tensor) else 'scalar'
                  for value in args[:2]]
        label = 'OperandShape/' + name + '/' + 'x'.join(shapes)
        self.counts[label] += 1
        with torch.profiler.record_function(label):
            return operation(*args, **(kwargs or {}))
