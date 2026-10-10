"""Default-off gate/up cache successor; actual represented inputs guard every hit."""
import hashlib
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROTOTYPE = HERE / 'sft31-current-MLP-base-output-cache-resume-20261010-candidate-v1.py'
PROTOTYPE_SHA = '534450c40e44d5ec28814f7ad19231ffe2f991677befad5162e2ba0e7740acc4'
if hashlib.sha256(PROTOTYPE.read_bytes()).hexdigest() != PROTOTYPE_SHA:
    raise ValueError('Frozen retained cache prototype')
_spec = importlib.util.spec_from_file_location('private_original_cache_contract', PROTOTYPE)
prototype = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(prototype)
require, owner_source = prototype.require, prototype.owner_source
ROLES = ('gate_proj', 'up_proj')
MAX_INPUT_BYTES, MAX_OUTPUT_BYTES = 1259274240, 10074193920
MAX_BYTES = MAX_INPUT_BYTES + MAX_OUTPUT_BYTES


class GateUpBaseCache(prototype.BaseOutputCache):
    def __init__(self, *args, **kwargs):
        require(tuple(kwargs.get('roles', ())) == ROLES, 'Only original gate/up frozen outputs')
        super().__init__(*args, **kwargs)
        self.inputs = {}
        self.input_bytes = self.input_peak_bytes = self.equal_checks = 0
        self.failures = []

    def poison(self, stage, error):
        self.blocked_on_failed_join = True
        if len(self.failures) < 8:
            self.failures.append(dict(stage=stage, type=type(error).__name__, message=str(error)[:512]))
        self.owner.poison('gate_up_cache_' + stage, error)

    def begin_cycle(self, *args):
        require(not self.inputs and self.input_bytes == 0, 'Prior original inputs retired before fresh cycle')
        return super().begin_cycle(*args)

    def get(self, inputs, spec):
        role = spec['stem'].rsplit('.', 1)[-1]
        if spec['layer'] not in self.layers or role not in self.roles or '.mlp.' not in spec['stem']:
            return super().get(inputs, spec)
        try:
            self.owner.validate(spec)
            require(not self.blocked_on_failed_join and self.active_chunk is not None
                    and self.cycle[0] == self.owner.generation
                    and self.active_chunk[0] == spec['layer'] == self.owner.current_layer
                    and inputs.dtype == self.owner.torch.bfloat16 and inputs.device == self.owner.device
                    and tuple(inputs.shape) == (1, self.active_chunk[2], 5376)
                    and spec['shape'][1] == 5376, 'Exact original gate/up BF16 represented input')
            key = (self.cycle, self.active_chunk)
            size = self.active_chunk[2] * 5376 * 2
            if key not in self.inputs:
                require(self.phase == 'forward' and self.bytes + size <= self.cap_bytes,
                        'One shared original-X clone per layer/chunk, charged before allocation')
                value = inputs.detach().clone()
                self.check_output(value, tuple(inputs.shape))
                self.inputs[key] = (value, self.identity(value), size)
                self.bytes += size
                self.input_bytes += size
                self.input_peak_bytes = max(self.input_peak_bytes, self.input_bytes)
                self.peak_bytes = max(self.peak_bytes, self.bytes)
            value, stamp, stored_size = self.inputs[key]
            require(self.identity(value) == stamp and stored_size == size,
                    'Retained original-X allocation/version/geometry remains unchanged')
            # Both original paired projections and EVERY replay hit use actual values.
            # A matching cycle/chunk/module key never establishes represented-input equality.
            self.equal_checks += 1
            require(self.owner.torch.equal(inputs.detach(), value),
                    'Actual represented BF16 replay input must equal retained original X')
            return super().get(inputs, spec)
        except BaseException as error:
            self.poison('input_or_output', error)
            raise

    def retire_after_existing_joins(self, layer, **joins):
        keys = [key for key in self.inputs if layer is None or key[1][0] == layer]
        try:
            for key in keys:
                value, stamp, _ = self.inputs[key]
                require(self.identity(value) == stamp, 'Original-X version unchanged before joined expiry')
            # Parent validates all outputs before removing any; failed joins remove none.
            super().retire_after_existing_joins(layer, **joins)
            for key in keys:
                size = self.inputs.pop(key)[2]
                self.bytes -= size
                self.input_bytes -= size
            require(self.bytes >= 0 and self.input_bytes >= 0, 'Exact combined input/output byte ledger')
        except BaseException as error:
            self.poison('retirement', error)
            raise

    def report(self):
        return dict(bytes=self.bytes, peak_bytes=self.peak_bytes, input_bytes=self.input_bytes,
                    input_peak_bytes=self.input_peak_bytes, hits=self.hits, misses=self.misses,
                    actual_equal_checks=self.equal_checks, unconsumed_retired=self.unconsumed_retired,
                    blocked=self.blocked_on_failed_join, failures=self.failures,
                    roles=list(ROLES), fit_qualified=False, performance_qualified=False)


if __name__ == '__main__':
    print('{"default_off":true,"framework_GPU_calls":0,"payload_bytes":0}')
