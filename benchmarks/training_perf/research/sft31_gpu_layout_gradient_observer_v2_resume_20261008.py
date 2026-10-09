"""Append-only capture budget correction over the frozen original observer.

Replay LoRA tensor values are redundant for the original-node local contraction
reference. Keep their callback/layout records, with no clone, and enforce the
complete predeclared per-key clone ledger before cloning any selected value.
"""
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE / 'sft31_gpu_layout_gradient_capture_v1.py'
spec = importlib.util.spec_from_file_location('_original_gradient_capture_v1', SOURCE)
original = importlib.util.module_from_spec(spec)
spec.loader.exec_module(original)


class Capture(original.Capture):
    def __init__(self, rank, mode, output, plan):
        super().__init__(rank, mode, output, plan)
        self.ledger = plan['capture']['clone_accounting']['per_rank'][str(rank)]
        self.omitted = set()
        original.require(self.ledger['full_bound_bytes'] * 6 <=
            plan['capture']['GPU_clone_cap_bytes'][str(rank)] * 5,
            'Clone cap must include at least twenty percent ledger headroom')

    def retain(self, key, tensor):
        if key.startswith(('checkpoint_recompute.layer9.q.lora_A.',
                           'checkpoint_recompute.layer9.q.lora_B.')):
            original.require(key not in self.omitted and key not in self.arrays,
                'Duplicate metadata-only replay callback: ' + key)
            _, count, suffix = key.rsplit('.', 2)
            original.require(count.startswith('call') and int(count[4:]) < 4
                and suffix in ('X', 'Y') and tensor.device.type == 'cuda'
                and str(tensor.dtype) == 'torch.bfloat16' and not hasattr(tensor, 'to_local'),
                'Unadmitted nested LoRA replay callback: ' + key)
            self.omitted.add(key)
            self.records.append({'key': key, 'actual_layout': original.layout(tensor),
                'clone_bytes': 0, 'phase_at_observation': 'backward_or_recompute',
                'omitted_value_reason': 'Replay LoRA clone omitted; original forward operands and original-node gradients retained'})
            return
        record = self.ledger['records'].get(key)
        original.require(record is not None and tensor.numel() * tensor.element_size()
            <= record['bound_bytes'], 'Unadmitted capture tensor or per-key bound exceeded: ' + key)
        super().retain(key, tensor)

    def finish(self):
        required = {key for key, value in self.ledger['records'].items() if value['required']}
        original.require(required <= set(self.arrays)
            and self.bytes <= self.ledger['full_bound_bytes'],
            'Incomplete mandatory capture or full deterministic clone bound exceeded')
        self.events.append({'event': 'v2_full_clone_accounting',
            'full_bound_bytes': self.ledger['full_bound_bytes'],
            'actual_clone_bytes': self.bytes, 'omitted_LoRA_replay_keys': sorted(self.omitted),
            'allowed_missing_replay_records': sorted(set(self.ledger['records']) - set(self.arrays)),
            'minimum_clone_cap_headroom_fraction': .2})
        super().finish()
