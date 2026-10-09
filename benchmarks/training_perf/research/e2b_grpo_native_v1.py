"""Native E2B GRPO factory/scoring preparation; no admission or rollout creation.

Real weight loading occurs only when make_policy is explicitly called. This
module reuses the existing clipped objective and BF16-softcap scoring helpers;
it does not import the 31B policy factory, density surrogate or rollout guards.
"""
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "models/gemma-4-E2B-it"
CONFIG_SHA256 = "1b28f3d2c3100f6c594754b81107428bd7b822a7f48272ca681dae9d2ec38330"


def reference(relative, digest):
    path = ROOT / relative
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Pinned GRPO reference changed: {path}")
    name = "_e2b_grpo_reference_" + path.stem
    spec = spec_from_file_location(name, str(path))
    module = module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


objective = reference("benchmarks/resum_training.py", "09a7985c4034309116c53cead0fef7378fa3d4500ba41422133e5d4bf7de4fb7")
scoring = reference("grpo_workstation_lab/adapters/qat_bf16_softcap_logprobs_v1.py", "f4f4feb4651a5278df0f574bc2a7af13a5dbdd27908282647d36a0e12bfcda1f")


class LoRA(nn.Module):
    def __init__(self, linear):
        super().__init__()
        self.base_layer = linear
        self.lora_A = nn.Linear(linear.in_features, 32, bias=False,
                                dtype=torch.bfloat16, device=linear.weight.device)
        self.lora_B = nn.Linear(32, linear.out_features, bias=False,
                                dtype=torch.bfloat16, device=linear.weight.device)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=5 ** .5)
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, inputs):
        return self.base_layer(inputs) + self.lora_B(self.lora_A(inputs)) * 2


class NativePolicy(nn.Module):
    def __init__(self, text, head):
        super().__init__()
        self.text_model, self.lm_head, self.config = text, head, text.config

    def forward(self, ids):
        return self.text_model(input_ids=ids, use_cache=False).last_hidden_state


def make_policy(base=BASE, *, device):
    """Load native BF16/eager E2B, freeze base, add only instantiated q/v LoRA.

    The caller owns GPU admission/leases. Device is explicit; no implicit GPU
    choice. CPU tests replace from_pretrained with meta/tiny fixture modules.
    """
    import transformers
    if Path(base).resolve() != BASE.resolve() or hashlib.sha256((Path(base) / "config.json").read_bytes()).hexdigest() != CONFIG_SHA256:
        raise ValueError("This native factory binds the pinned E2B base only")
    if transformers.__version__ != "5.17.0":
        raise ValueError("Native E2B factory requires pinned Transformers5.17.0")
    model = transformers.Gemma4ForConditionalGeneration.from_pretrained(
        base, dtype=torch.bfloat16, attn_implementation="eager",
        local_files_only=True, device_map={"": device})
    model.requires_grad_(False)
    text, head = model.model.language_model, model.lm_head
    torch.manual_seed(7)  # Loader RNG use must not change adapter initialization.
    targets = []
    for index, layer in enumerate(text.layers):
        for name in ("q_proj", "v_proj"):
            linear = getattr(layer.self_attn, name, None)
            if isinstance(linear, nn.Linear):
                setattr(layer.self_attn, name, LoRA(linear))
                targets.append(f"text_model.layers.{index}.self_attn.{name}")
    if sum(name.endswith("q_proj") for name in targets) != 35 or sum(name.endswith("v_proj") for name in targets) != 15:
        raise ValueError("Native E2B instantiated adapter topology must be35q/15v")
    text.config.use_cache = False
    text.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    policy = NativePolicy(text, head)
    policy.adapter_target_names = tuple(targets)
    policy.base_model_path = str(BASE)
    return policy.train()


def score_selected_actions(policy, segment, *, chunk_size=128):
    """Return current native scores for original true mask positions only.

    The caller must bind actual E2B actor/current-policy provenance separately.
    Prompt, tool and frozen-compactor masks are supplied, never reconstructed.
    """
    segment = objective.Segment.from_dict({"input_ids": segment.input_ids,
        "action_mask": segment.action_mask, "old_logprobs": segment.old_logprobs,
        "resum_segment_index": segment.resum_segment_index})
    device = next(policy.parameters()).device
    ids = torch.tensor(segment.input_ids, dtype=torch.long, device=device)
    positions = torch.tensor([i for i, active in enumerate(segment.action_mask) if active],
                             dtype=torch.long, device=device)
    hidden = policy(ids.unsqueeze(0)).squeeze(0)
    return scoring.selected_logprobs(hidden, policy.lm_head, ids, positions,
        chunk_size=chunk_size, softcap=policy.config.final_logit_softcapping)


def segment_loss(policy, segment, advantage, *, compaction_action_count, compaction_count,
                 chunk_size=128):
    """Thin native-score adapter to the unchanged clipped interval objective.

    DDP world scaling, unique-parameter grad norm, group validation and the
    zero-variance no-step rule belong to the future caller, not this helper.
    """
    if compaction_action_count < segment.action_count or compaction_count < 1:
        raise ValueError("Complete-group nonempty interval denominators required")
    current = score_selected_actions(policy, segment, chunk_size=chunk_size)
    old = torch.tensor([value for value, active in zip(segment.old_logprobs, segment.action_mask) if active],
                       dtype=torch.float32, device=current.device)
    return objective.clipped_grpo_loss(current, old, advantage, clip_epsilon=.2) / (
        compaction_action_count * compaction_count)
