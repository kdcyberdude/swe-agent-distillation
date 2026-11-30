"""Student LoRA learner for on-policy distillation.

Runs as one long-lived process on the student GPU and takes JSON commands on
stdin (accumulate, step, probe, adapter, checkpoint, release, exit); replies are stdout lines
starting with `@@OPD `. Gradients of one collection group are accumulated over
memory-sized sequences as an unnormalized sum and divided by the group's
supervised-token count at the update, so uneven microbatches are weighted right.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from loss import merge_stats, span_terms

BASE = Path('/alex/gemma_swe_artifacts/models/gemma-4-e4b-it-qat-w4a16-ct')
# Attention and MLP projections of every text decoder layer; no embeddings, head, vision or audio.
TARGETS = r'model\.language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))'
RECIPE = dict(rank=32, alpha=32, dropout=0., targets=TARGETS, lr=2e-5, schedule='constant', warmup=0,
              optimizer='torch.optim.AdamW', betas=[0.9, 0.999], eps=1e-8, weight_decay=0., clip_norm=1.,
              ratio_clip=[0.8, 1.2], seed=3407)


def pack(sequences, limit):
    """Lay sequences out as prefix trees of at most `limit` tokens each (one longer sequence stays whole).

    The calls of one rollout repeat most of their context. In a tree every distinct prefix is one run of
    tokens, computed once; a later sequence only adds the tokens after its longest shared prefix. Returns
    [dict(tokens, depth, segments=[(start, stop, parent)], members=[(sequence, index)])], where depth is a
    token's position in its own sequence and index maps a sequence's positions to tree tokens.
    """
    packs, current = [], None
    for sequence in sequences:
        ids = sequence['input_ids']
        while True:
            if current is None:
                current = dict(tokens=[], depth=[], segments=[], members=[], children={})
            node, index = -1, []
            for token in ids:
                child = current['children'].get((node, token))
                if child is None:
                    break
                index.append(child)
                node = child
            if not current['tokens'] or len(current['tokens']) + len(ids) - len(index) <= limit:
                break
            packs.append(current)
            current = None
        start = len(current['tokens'])
        if len(index) < len(ids):
            current['segments'].append((start, start + len(ids) - len(index), node))
        for position in range(len(index), len(ids)):
            here = len(current['tokens'])
            current['children'][(node, ids[position])] = here
            current['tokens'].append(ids[position])
            current['depth'].append(position)
            index.append(here)
            node = here
        current['members'].append((sequence, index))
    if current is not None:
        packs.append(current)
    for item in packs:
        del item['children']
    return packs


def batches(items, budget):
    """Group plain sequences for one forward pass: longest length times count is at most `budget` tokens.

    Shorter sequences are padded on the right, which changes nothing for the tokens before the padding.
    """
    plain = sorted((item for item in items if len(item['segments']) == 1), key=lambda item: -len(item['tokens']))
    groups, current = [[item] for item in items if len(item['segments']) != 1], []
    for item in plain:
        if current and len(current[0]['tokens']) * (len(current) + 1) > budget:
            groups.append(current)
            current = []
        current.append(item)
    return groups + ([current] if current else [])


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


class Learner:
    def __init__(self, model, recipe, device, head_chunk=512):
        import torch
        self.torch, self.model, self.recipe, self.device, self.head_chunk = torch, model, recipe, device, head_chunk
        named = list(model.named_parameters())
        if any(p.requires_grad != ('.lora_' in name) for name, p in named):
            raise ValueError('only LoRA parameters may be trainable')
        self.parameters = [p for _, p in named if p.requires_grad]
        self.frozen = [p for _, p in named if not p.requires_grad]
        self.head = model.get_output_embeddings()
        if any(p.requires_grad for p in self.head.parameters()):
            raise ValueError('the output head must stay frozen')
        config = model.config
        self.softcap = getattr(config.get_text_config() if hasattr(config, 'get_text_config') else config,
                               'final_logit_softcapping', None)
        self.optimizer = torch.optim.AdamW(self.parameters, lr=recipe['lr'], betas=tuple(recipe['betas']),
                                           eps=recipe['eps'], weight_decay=recipe['weight_decay'])
        text = config.get_text_config() if hasattr(config, 'get_text_config') else config
        self.sliding_window = text.sliding_window
        self.dtype = self.head.weight.dtype
        # The attention implementation decides the mask format: boolean (True = attend) or additive.
        from transformers.masking_utils import create_sliding_window_causal_mask
        # Longer than the window: for a shorter input the model needs no sliding mask and returns none.
        sample = create_sliding_window_causal_mask(config=text, inputs_embeds=torch.zeros(1, self.sliding_window + 2, 1, dtype=self.dtype),
                                                   attention_mask=None, past_key_values=None)
        self.additive_masks = sample.dtype != torch.bool
        self.updates = 0
        self.reset()

    def reset(self):
        self.optimizer.zero_grad(set_to_none=True)
        self.group = {}
        self.off = None  # Off-policy gradient sum (`accumulate_offpolicy`), kept apart from the on-policy one.
        self.off_stats = {}
        self.off_scaled = False  # `accumulate_offpolicy(scale=...)`: the sum already carries its coefficients.

    def masks(self, item):
        """Attention masks of a prefix tree: a token sees itself and the tokens before it in its own sequence."""
        torch = self.torch
        length = len(item['tokens'])
        allowed = torch.zeros(length, length, dtype=torch.bool, device=self.device)
        for start, stop, parent in item['segments']:
            if parent >= 0:
                allowed[start:stop] = allowed[parent]
            allowed[start:stop, start:stop] = torch.ones(stop - start, stop - start, dtype=torch.bool,
                                                         device=self.device).tril_()
        depth = torch.tensor(item['depth'], device=self.device)
        window = allowed.clone()
        for start in range(0, length, 4096):  # Same rule as the model's own mask: key position > query position - window.
            window[start:start + 4096] &= depth[None, :] > depth[start:start + 4096, None] - self.sliding_window
        result = {'full_attention': allowed[None, None], 'sliding_attention': window[None, None]}
        if self.additive_masks:
            low = torch.finfo(self.dtype).min
            result = {k: torch.zeros(v.shape, dtype=self.dtype, device=self.device).masked_fill_(~v, low)
                      for k, v in result.items()}
        return result, depth[None]

    def hidden(self, items):
        """Final hidden states, one row per token: of one tree, or of several plain sequences padded to one batch
        (row = sequence number * longest length + position). The vocabulary head is skipped."""
        torch = self.torch
        width = max(len(item['tokens']) for item in items)
        ids = torch.tensor([item['tokens'] + [0] * (width - len(item['tokens'])) for item in items], device=self.device)
        captured = {}
        def hook(module, arguments):
            captured['h'] = arguments[0]
            return (arguments[0][:, :1],)
        handle = self.head.register_forward_pre_hook(hook)
        try:
            if all(len(item['segments']) == 1 for item in items):  # Plain sequences: the model's own causal masks.
                self.model(input_ids=ids, use_cache=False)
            else:
                masks, depth = self.masks(items[0])
                self.model(input_ids=ids, attention_mask=masks, position_ids=depth, use_cache=False)
        finally:
            handle.remove()
        if 'h' not in captured or captured['h'].shape[:2] != ids.shape:
            raise RuntimeError('the model did not route full hidden states through its output head')
        return captured['h'].reshape(ids.numel(), -1)

    def token_logp(self, hidden, targets, entropy=False):
        """log p(target) at each row of hidden states (float32), optionally with entropy."""
        torch = self.torch
        logits = self.head(hidden)
        if self.softcap is not None:
            logits = torch.tanh(logits / self.softcap) * self.softcap
        logp = logits.float().log_softmax(-1)
        chosen = logp.gather(-1, targets[:, None])[:, 0]
        return (chosen, -(logp.exp() * logp).sum(-1)) if entropy else chosen

    def supervised(self, items):
        """Hidden rows that predict a generated token, the tokens, and their annotations, in sequence order."""
        torch = self.torch
        width = max(len(item['tokens']) for item in items)
        rows, targets, token_span, teacher, weight, behavior, offset = [], [], [], [], [], [], 0
        for number, item in enumerate(items):
            for sequence, index in item['members']:
                for turn in sequence['turns']:
                    if turn['start'] < 1:
                        raise ValueError('a generated turn needs at least one context token')
                    rows += [number * width + i for i in index[turn['start'] - 1:turn['stop'] - 1]]
                    targets += sequence['input_ids'][turn['start']:turn['stop']]
                    if 'token_span' in turn:
                        token_span += [offset + s for s in turn['token_span']]
                        teacher += turn['teacher_span_logp']
                        weight += turn['span_weight']
                        behavior += turn['behavior_logp']
                        offset += len(turn['teacher_span_logp'])
        if token_span and (len(token_span) != len(rows) or len(behavior) != len(rows)):
            raise ValueError('turn annotations do not cover its generated tokens')
        return (torch.tensor(rows, device=self.device), torch.tensor(targets, device=self.device),
                torch.tensor(token_span), torch.tensor(teacher, dtype=torch.double), torch.tensor(weight),
                torch.tensor(behavior))

    def score(self, item):
        """Current log-probability of every generated token of one tree (no gradient)."""
        torch = self.torch
        self.model.eval()
        rows, targets = self.supervised([item])[:2]
        with torch.no_grad():
            hidden = self.hidden([item])[rows]
            parts = [self.token_logp(hidden[i:i + self.head_chunk], targets[i:i + self.head_chunk])
                     for i in range(0, len(rows), self.head_chunk)]
        return torch.cat(parts).cpu()

    def probe(self, item):
        """Sums for the importance-weighted reverse-KL estimate of one tree at the current weights (no gradient)."""
        torch = self.torch
        _, _, token_span, teacher, weight, behavior = self.supervised([item])
        current = self.score(item).double()
        spans = len(teacher)
        own = torch.zeros(spans, dtype=torch.double).index_add_(0, token_span, current)
        old = torch.zeros(spans, dtype=torch.double).index_add_(0, token_span, behavior.double())
        size = torch.zeros(spans, dtype=torch.double).index_add_(0, token_span, torch.ones(len(current), dtype=torch.double))
        keep = weight.double()
        ratio = (own - old).exp()
        return dict(kl_sum=(keep * ratio * (own - teacher)).sum().item(), gap_sum=(keep * (teacher - own)).sum().item(),
                    tokens=(keep * size).sum().item())

    def accumulate(self, items):
        """Add the unnormalized loss gradient of one forward pass (see `hidden`) to the group; returns its statistics."""
        torch = self.torch
        self.model.train()
        rows, targets, token_span, teacher, weight, behavior = self.supervised(items)
        full = self.hidden(items)
        leaf = full.detach()[rows].requires_grad_(True)
        logp, entropy = [], []
        for i in range(0, len(rows), self.head_chunk):
            part = leaf[i:i + self.head_chunk]
            chosen, h = self.token_logp(part, targets[i:i + self.head_chunk], entropy=True)
            # Each token's log-probability depends on its own hidden row only, so this
            # leaves d log p_i / d h_i in leaf.grad for every row.
            chosen.sum().backward()
            logp.append(chosen.detach())
            entropy.append(h.detach())
        logp = torch.cat(logp).cpu()
        coefficient, stats = span_terms(logp, behavior, token_span, teacher, weight, self.recipe['ratio_clip'],
                                         self.recipe.get('ppo_clip', False), self.recipe.get('advantage_clip', 0.))
        gradient = torch.zeros_like(full)
        # index_add: two sequences of a tree can supervise the same token position.
        gradient.index_add_(0, rows, (leaf.grad * coefficient.to(self.device)[:, None]).to(full.dtype))
        full.backward(gradient)
        stats.update(entropy_sum=torch.cat(entropy).sum().item(), scored_tokens=len(rows),
                     context_tokens=sum(len(item['tokens']) for item in items),
                     sequences=sum(len(item['members']) for item in items),
                     sequence_tokens=sum(len(s['input_ids']) for item in items for s, _ in item['members']))
        if not all(math.isfinite(v) for v in stats.values()):
            raise FloatingPointError('nonfinite loss statistics')
        merge_stats(self.group, stats)
        return stats

    def accumulate_offpolicy(self, items, scale=None):
        """Add the gradient of the weighted negative log-likelihood of off-policy target tokens (teacher
        trajectories rendered for the student, `offpolicy.py`) to a separate sum; the update mixes it with the
        on-policy sum by `lmbda`. Each turn carries `weight` per target token. With `scale` every weight is
        multiplied by it and the update adds the sum as it is (several supervised sources, each with its own
        coefficient: `run.py --teacher-weight`, `--own-weight`)."""
        torch = self.torch
        if self.off is not None and self.off_scaled != (scale is not None):
            raise ValueError('scaled and unscaled off-policy sums cannot be mixed in one update')
        self.off_scaled = scale is not None
        self.model.train()
        width = max(len(item['tokens']) for item in items)
        rows, targets, weights = [], [], []
        for number, item in enumerate(items):
            for sequence, index in item['members']:
                for turn in sequence['turns']:
                    if turn['start'] < 1:
                        raise ValueError('a target turn needs at least one context token')
                    rows += [number * width + i for i in index[turn['start'] - 1:turn['stop'] - 1]]
                    targets += sequence['input_ids'][turn['start']:turn['stop']]
                    weights += [turn['weight'] * (1. if scale is None else scale)] * (turn['stop'] - turn['start'])
        rows, targets = torch.tensor(rows, device=self.device), torch.tensor(targets, device=self.device)
        weights = torch.tensor(weights, dtype=torch.float, device=self.device)
        on = [p.grad for p in self.parameters]  # The on-policy sum is set aside while this one is computed.
        kept = [None if g is None else g.clone() for g in (self.off or [None] * len(self.parameters))]
        for p, grad in zip(self.parameters, self.off or [None] * len(self.parameters)):
            p.grad = grad
        try:
            full = self.hidden(items)
            leaf = full.detach()[rows].requires_grad_(True)
            logp = []
            for i in range(0, len(rows), self.head_chunk):
                chosen = self.token_logp(leaf[i:i + self.head_chunk], targets[i:i + self.head_chunk])
                chosen.sum().backward()
                logp.append(chosen.detach())
            logp = torch.cat(logp)
            gradient = torch.zeros_like(full)
            gradient.index_add_(0, rows, (leaf.grad * -weights[:, None]).to(full.dtype))
            full.backward(gradient)
            self.off = [p.grad for p in self.parameters]
        except BaseException:  # A failed pass (out of memory) adds nothing: the earlier sum is restored.
            self.off = None if all(g is None for g in kept) else kept
            raise
        finally:
            for p, grad in zip(self.parameters, on):
                p.grad = grad
        stats = dict(off_nll_sum=-(weights * logp).sum().item(), off_weight=weights.sum().item(),
                     off_tokens=len(rows), off_context_tokens=sum(len(item['tokens']) for item in items))
        if not all(math.isfinite(v) for v in stats.values()):
            raise FloatingPointError('nonfinite off-policy statistics')
        merge_stats(self.off_stats, stats)
        return stats

    def cap_source(self, before, cap=None):
        """What the off-policy sum gained since `before` (a copy of it, or None for an empty sum): its norm, and
        with `cap` the gain is scaled down to at most cap * (norm of lmbda * the on-policy gradient as it enters
        the update). One source's few episodes then cannot outweigh the group (r20 update 8: the student's own
        passes at 2.7 times the on-policy gradient, after 0.4 to 0.9 times in the updates before). Returns
        (norm before the cap, factor applied)."""
        gains = [None if g is None else g if b is None else g - b
                 for g, b in zip(self.off, before or [None] * len(self.off))]
        norm = math.sqrt(sum(g.double().square().sum().item() for g in gains if g is not None))
        tokens = self.group.get('tokens', 0)
        if not cap or tokens <= 0 or norm <= 0:
            return norm, 1.
        on = self.recipe.get('lmbda', 1.) / tokens * math.sqrt(sum(
            p.grad.double().square().sum().item() for p in self.parameters if p.grad is not None))
        factor = min(1., cap * on / norm)
        if factor < 1:
            for g, b in zip(self.off, before or [None] * len(self.off)):
                if g is None:
                    continue
                if b is None:
                    g.mul_(factor)
                else:
                    g.sub_(b).mul_(factor).add_(b)
        return norm, factor

    def step(self, max_behavior_gap=None):
        """One optimizer update from the accumulated group.

        With an off-policy sum (`accumulate_offpolicy`) and `lmbda` < 1, the gradient is
        lmbda * (on-policy loss per supervised token) + (1 - lmbda) * (off-policy NLL per unit weight),
        GKD's (1 - lambda) L_offpolicy + lambda L_onpolicy, with lambda the on-policy share. `off_coefficient`
        (run.py --corrections-weight) replaces 1 - lmbda as the off-policy term's coefficient: lmbda 1 then keeps
        the whole on-policy loss beside it."""
        torch = self.torch
        tokens = self.group.get('tokens', 0)
        lmbda = self.recipe.get('lmbda', 1.)
        share = self.recipe.get('off_coefficient')
        share = 1 - lmbda if share is None else share
        if self.off_scaled:  # The sum is coefficient * (mean NLL over a source's episodes), source by source.
            share = self.off_stats.get('off_weight', 0)
        off_weight = self.off_stats.get('off_weight', 0) if self.off is not None and share > 0 else 0
        if tokens <= 0 and off_weight <= 0:
            self.reset()
            return dict(skipped='no supervised tokens')
        gap = self.group['behavior_gap_sum'] / self.group['scored_tokens'] if tokens > 0 else 0.
        if max_behavior_gap is not None and gap > max_behavior_gap:
            self.reset()
            return dict(refused='server and learner log-probabilities differ', behavior_logp_gap_mean=gap)
        if any(p.grad is not None for p in self.frozen):
            raise FloatingPointError('gradient reached a frozen base parameter')
        for p in self.parameters:
            if p.grad is not None:
                p.grad /= max(tokens, 1e-9)
        size = lambda grads: math.sqrt(sum(g.double().square().sum().item() for g in grads if g is not None))
        # The two parts of the update as they enter it: lmbda * on-policy and the weighted supervised sum.
        parts = dict(grad_norm_on=lmbda * size([p.grad for p in self.parameters]) if tokens > 0 else 0.,
                     grad_norm_off=size(self.off) * share / off_weight if off_weight > 0 else 0.)
        if off_weight > 0:
            for p, off in zip(self.parameters, self.off):
                if off is None:
                    continue
                on = p.grad if tokens > 0 else None
                p.grad = off * (share / off_weight) if on is None else on.mul_(lmbda).add_(off, alpha=share / off_weight)
        elif tokens > 0 and lmbda != 1 and self.recipe.get('lmbda_always'):
            # No supervised source this update (its episodes were not graded yet): the on-policy part keeps its
            # coefficient. Without this it entered at 1 (r18 updates 27-28 at lmbda 0.3: norm 0.30 instead of 0.09).
            for p in self.parameters:
                if p.grad is not None:
                    p.grad.mul_(lmbda)
        norm = torch.nn.utils.clip_grad_norm_(self.parameters, self.recipe['clip_norm'], error_if_nonfinite=True).item()
        if self.recipe.get('warmup'):  # Linear warm-up: Adam's first steps move every weight by the full rate.
            for group in self.optimizer.param_groups:
                group['lr'] = self.recipe['lr'] * min(1., (self.updates + 1) / self.recipe['warmup'])
        before = [p.detach().clone() for p in self.parameters]
        self.optimizer.step()
        moved = math.sqrt(sum((p.detach() - b).double().square().sum().item() for p, b in zip(self.parameters, before)))
        if any(not torch.isfinite(p).all() for p in self.parameters):
            raise FloatingPointError('nonfinite adapter')
        g = self.group
        off = dict(off_nll_per_unit=self.off_stats['off_nll_sum'] / off_weight, off_tokens=self.off_stats['off_tokens'],
                   off_context_tokens=self.off_stats['off_context_tokens'], lmbda=lmbda, off_coefficient=share) if off_weight > 0 else {}
        off.update(parts)
        if tokens <= 0:  # Off-policy data only.
            self.updates += 1
            self.reset()
            return dict(off, grad_norm=norm, adapter_step_norm=moved, lr=self.optimizer.param_groups[0]['lr'],
                        supervised_tokens=0)
        result = dict(off, loss=g['loss_sum'] / tokens, grad_norm=norm, adapter_step_norm=moved,
                      lr=self.optimizer.param_groups[0]['lr'], supervised_tokens=tokens, spans=g['spans'],
                      masked_span_tokens=g['masked_tokens'], sequences=g['sequences'],
                      context_tokens=g['context_tokens'], sequence_tokens=g['sequence_tokens'],
                      teacher_logp_per_token=g['teacher_logp_sum'] / tokens,
                      student_logp_per_token=g['student_logp_sum'] / tokens,
                      # Mean over supervised student tokens of log q(span) - log p(span): an aligned score gap.
                      aligned_score_gap_per_token=(g['teacher_logp_sum'] - g['student_logp_sum']) / tokens,
                      advantage_min=g['advantage_min'], advantage_max=g['advantage_max'],
                      ratio_min=g['ratio_min'], ratio_max=g['ratio_max'], ratio_clipped_spans=g['ratio_clipped'],
                      advantage_clipped_spans=g['advantage_clipped'],
                      advantage_clipped_share=g['advantage_clipped'] / max(g['spans'], 1),
                      behavior_logp_gap_mean=g['behavior_gap_sum'] / g['scored_tokens'],
                      behavior_logp_gap_max=g['behavior_gap_max'],
                      multi_token_spans=g['multi_token_spans'], entropy=g['entropy_sum'] / g['scored_tokens'])
        self.updates += 1
        self.reset()
        return result

    def export(self, path):
        """A helper's part of a group (unnormalized gradient sums and statistics) for the main learner; resets."""
        torch = self.torch
        torch.save(dict(grads=[None if p.grad is None else p.grad.cpu() for p in self.parameters], group=self.group,
                        off=None if self.off is None else [None if g is None else g.cpu() for g in self.off],
                        off_stats=self.off_stats, off_scaled=self.off_scaled), path)
        self.reset()

    def merge(self, path):
        """Add a helper's exported part: the group is then the same sum as if one learner had computed it all."""
        torch = self.torch
        part = torch.load(path, map_location='cpu', weights_only=False)
        if len(part['grads']) != len(self.parameters):
            raise ValueError('helper gradients do not match the learner parameters')
        for p, grad in zip(self.parameters, part['grads']):
            if grad is not None:
                grad = grad.to(p.device, p.dtype)
                p.grad = grad if p.grad is None else p.grad.add_(grad)
        merge_stats(self.group, part['group'])
        if part.get('off') is not None:  # The helper's off-policy (supervised) sum, e.g. sft.py's whole update.
            if self.off is not None and self.off_scaled != part['off_scaled']:
                raise ValueError('scaled and unscaled off-policy sums cannot be mixed in one update')
            self.off_scaled = part['off_scaled']
            self.off = [mine if g is None else g.to(p.device, p.dtype) if mine is None else mine.add_(g.to(p.device, p.dtype))
                        for p, mine, g in zip(self.parameters, self.off or [None] * len(self.parameters), part['off'])]
            merge_stats(self.off_stats, part['off_stats'])

    def save_adapter(self, directory):
        self.model.save_pretrained(str(directory), safe_serialization=True)

    def checkpoint(self, directory, extra):
        torch = self.torch
        directory = Path(directory)
        directory.mkdir(parents=True)
        self.save_adapter(directory / 'adapter')
        state = dict(optimizer=self.optimizer.state_dict(), updates=self.updates, recipe=self.recipe,
                     torch_rng=torch.get_rng_state(), extra=extra)
        if self.device != 'cpu':
            state['cuda_rng'] = torch.cuda.get_rng_state()
        torch.save(state, directory / 'state.pt')
        (directory / 'sha256.json').write_text(json.dumps(
            {str(p.relative_to(directory)): sha(p) for p in sorted(directory.rglob('*')) if p.is_file()}, indent=2) + '\n')

    def restore(self, directory, optimizer=True):
        """Load adapter weights and, for a resume, the optimizer and counters."""
        torch = self.torch
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        directory = Path(directory)
        hashes = json.loads((directory / 'sha256.json').read_text()) if (directory / 'sha256.json').exists() else {}
        if any(sha(directory / name) != digest for name, digest in hashes.items()):
            raise ValueError('checkpoint integrity mismatch')
        adapter = directory / 'adapter' if (directory / 'adapter').is_dir() else directory
        result = set_peft_model_state_dict(self.model, load_file(str(adapter / 'adapter_model.safetensors')))
        if result.unexpected_keys or any('.lora_' in key for key in result.missing_keys):
            raise ValueError('adapter keys differ from the learner')
        if not optimizer:
            return None
        state = torch.load(directory / 'state.pt', map_location='cpu', weights_only=False)
        fixed = ('rank', 'alpha', 'targets', 'optimizer')
        if any(state['recipe'][key] != self.recipe[key] for key in fixed):
            raise ValueError('checkpoint was trained with another adapter shape or optimizer')
        self.optimizer.load_state_dict(state['optimizer'])
        for group in self.optimizer.param_groups:  # Constant rate; a changed --lr takes effect on resume.
            group['lr'] = self.recipe['lr']
        torch.set_rng_state(state['torch_rng'])
        if 'cuda_rng' in state and self.device != 'cpu':
            torch.cuda.set_rng_state(state['cuda_rng'])
        self.updates = state['updates']
        return state['extra']


def load_unsloth(recipe, work):
    """Exact published INT4 E4B base kept packed, plus LoRA (the project's qualified SFT path)."""
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    from unsloth import FastModel
    import torch
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(recipe['seed'])
    if not os.environ.get('CUDA_VISIBLE_DEVICES', '').startswith('GPU-') or torch.cuda.device_count() != 1:
        raise ValueError('requires one GPU selected by UUID')
    model, _ = FastModel.from_pretrained(str(BASE), max_seq_length=32768, load_in_4bit=True, dtype=torch.bfloat16,
                                         full_finetuning=False, local_files_only=True)
    if (not any(getattr(m, '_unsloth_int4_packed_linear', False) for m in model.modules())
            or any(type(m).__name__ == 'Linear4bit' for m in model.modules())):
        raise ValueError('exact packed base required; NF4 substitution refused')
    model = FastModel.get_peft_model(
        model, r=recipe['rank'], lora_alpha=recipe['alpha'], target_modules=recipe['targets'],
        finetune_vision_layers=False, finetune_language_layers=True, finetune_attention_modules=True,
        finetune_mlp_modules=True, use_gradient_checkpointing='unsloth', lora_dropout=recipe['dropout'], bias='none',
        random_state=recipe['seed'], temporary_location=str(work / 'offload'))
    return model


def head_gate(learner, input_ids):
    """The learner's own head path must reproduce the model's logits."""
    torch = learner.torch
    learner.model.eval()
    ids = torch.tensor([input_ids], device=learner.device)
    sequence = dict(input_ids=input_ids, turns=[dict(start=1, stop=len(input_ids))])
    with torch.no_grad():
        logits = learner.model(input_ids=ids, use_cache=False).logits[0, :-1].float()
        reference = logits.log_softmax(-1).gather(-1, ids[0, 1:, None])[:, 0].cpu()
    difference = (learner.score(pack([sequence], 0)[0]) - reference).abs().max().item()
    if not difference < 1e-3:
        raise ValueError(f'head path differs from the model logits by {difference}')
    return dict(max_abs_logp_difference=difference, tokens=len(input_ids) - 1)


def tree_gate(learner):
    """Sequences computed together as one prefix tree must score like the same sequences computed alone.

    BF16 results move with the input's shape (mean 0.03 nats per token on E4B for the same tokens inside a
    longer input), so the tree is held to that measured noise, and the mask path itself to exactness: one
    sequence given as two tree segments has the model's own causal masks and must score identically.
    """
    torch = learner.torch
    window, vocabulary = learner.sliding_window, learner.head.weight.shape[0] - 2
    def run(kind, count):
        return [2 + (kind * 7919 + i * (kind + 2)) % vocabulary for i in range(count)]
    def whole(ids):
        return dict(input_ids=ids, turns=[dict(start=1, stop=len(ids))])
    trunk = run(0, window + window // 2)  # Longer than the sliding window, so the window rule is exercised.
    sequences = [whole(ids) for ids in (
        trunk + run(1, window // 2), trunk + run(2, window + 7), trunk[:window - 5] + run(3, window // 2),
        trunk[:window + 9] + run(4, 40) + run(1, 30))]
    together = pack(sequences, 10**9)
    if len(together) != 1 or len(together[0]['segments']) != len(sequences):
        raise ValueError('test sequences did not form one tree')
    alone = [learner.score(pack([s], 0)[0]) for s in sequences]
    chain = pack([sequences[1]], 0)[0]
    cut = len(chain['tokens']) // 2
    masked = dict(chain, segments=[(0, cut, -1), (cut, len(chain['tokens']), cut - 1)])
    exact = (learner.score(masked) - alone[1]).abs().max().item()
    longer = dict(input_ids=sequences[0]['input_ids'] + run(5, window), turns=sequences[0]['turns'])
    noise = (learner.score(pack([longer], 0)[0]) - alone[0]).abs().mean().item()
    difference = (learner.score(together[0]) - torch.cat(alone)).abs()
    result = dict(explicit_mask_max_abs_logp_difference=exact, shape_noise_mean_abs_logp=noise,
                  tree_mean_abs_logp_difference=difference.mean().item(),
                  tree_max_abs_logp_difference=difference.max().item(),
                  tokens=len(difference), tree_tokens=len(together[0]['tokens']))
    if not exact < 1e-3 or not result['tree_mean_abs_logp_difference'] < 3 * noise + 1e-3:
        raise ValueError(f'prefix-tree scores differ from separate scores: {result}')
    return result


def reply(value):
    print('@@OPD ' + json.dumps(value), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, required=True, help='Scratch directory of this run')
    parser.add_argument('--resume', type=Path, help='Checkpoint directory to continue from')
    parser.add_argument('--init-adapter', type=Path, help='Adapter weights for a fresh run (default: new LoRA, B=0)')
    parser.add_argument('--lr', type=float, default=RECIPE['lr'])
    parser.add_argument('--kernel-backend', choices=('native', 'native-sparse-mlp'), default='native-sparse-mlp')
    # Off: correct (tree_gate) but about ten times slower here, because the training stack's fast
    # sliding-window attention only handles plain causal masks.
    parser.add_argument('--pack-tokens', type=int, default=0,
                        help='Largest prefix tree per forward pass; 0 computes every sequence alone')
    parser.add_argument('--batch-tokens', type=int, default=0,
                        help='Padded tokens per forward pass (longest sequence times count); 0 = one sequence each')
    parser.add_argument('--ppo-clip', action='store_true', help='PPO minimum instead of truncated importance weights')
    parser.add_argument('--lmbda-always', action='store_true',
                        help='lmbda scales the on-policy gradient also in an update without an off-policy sum')
    parser.add_argument('--advantage-clip', type=float, default=0.,
                        help='Bound on a span advantage per student token of the span; 0 = none')
    parser.add_argument('--lmbda', type=float, default=1.,
                        help='On-policy share of the objective; 1 - lmbda goes to the off-policy NLL (GKD)')
    parser.add_argument('--off-coefficient', type=float,
                        help='Coefficient of the off-policy NLL instead of 1 - lmbda (run.py --corrections)')
    parser.add_argument('--warmup', type=int, default=0, help='Optimizer steps of linear learning-rate warm-up')
    parser.add_argument('--clip-norm', type=float, default=RECIPE['clip_norm'], help='Gradient norm clip of an update')
    parser.add_argument('--tiny-base', type=Path, help='CPU test only: small model directory instead of E4B')
    parser.add_argument('--tiny-targets', default=r'.*\.(q_proj|v_proj)')
    args = parser.parse_args()
    recipe = dict(RECIPE, lr=args.lr, kernel_backend=args.kernel_backend, ppo_clip=args.ppo_clip, lmbda=args.lmbda,
                  warmup=args.warmup, advantage_clip=args.advantage_clip, off_coefficient=args.off_coefficient,
                  lmbda_always=args.lmbda_always, clip_norm=args.clip_norm)
    kernels = None
    if args.tiny_base:  # CPU pipeline test: any small causal LM directory, plain PEFT.
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM
        torch.manual_seed(recipe['seed'])
        recipe.update(targets=args.tiny_targets, kernel_backend='native', base=str(args.tiny_base))
        model = get_peft_model(AutoModelForCausalLM.from_pretrained(args.tiny_base), LoraConfig(
            r=recipe['rank'], lora_alpha=recipe['alpha'], lora_dropout=0., target_modules=args.tiny_targets))
        device, base = 'cpu', args.tiny_base
    else:
        model = load_unsloth(recipe, args.work)
        import torch
        if args.kernel_backend != 'native':
            sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'training_perf'))
            from e4b_sft_kernels import install
            kernels, _, _ = install(model, args.kernel_backend)
        device, base = 'cuda', BASE
    learner = Learner(model, recipe, device)
    def gpu(name):
        return getattr(torch.cuda, name)() if device == 'cuda' else 0
    extra = None
    if args.resume:
        extra = learner.restore(args.resume)
    elif args.init_adapter:
        learner.restore(args.init_adapter, optimizer=False)
    gate = head_gate(learner, list(range(2, 66 if args.tiny_base else 258)))
    tree = tree_gate(learner)
    gpu('empty_cache')
    reply(dict(ready=True, updates=learner.updates, extra=extra, head_gate=gate, tree_gate=tree, recipe=recipe,
               trainable_parameters=sum(p.numel() for p in learner.parameters),
               resident_bytes=gpu('memory_allocated'),
               base_config_sha256=sha(Path(base) / 'config.json')))
    try:
        for line in sys.stdin:
            command = json.loads(line)
            op = command['op']
            if op == 'exit':
                break
            gpu('reset_peak_memory_stats')
            if op == 'accumulate':
                done, skipped = [], []
                todo = batches([item for path in command['paths']
                                for item in pack(json.loads(Path(path).read_text())['sequences'], args.pack_tokens)],
                               args.batch_tokens)
                while todo:
                    items = todo.pop(0)
                    # A backward that runs out of memory leaves partial sums, so keep a copy to restore.
                    kept = [None if p.grad is None else p.grad.clone() for p in learner.parameters]
                    try:
                        done.append(learner.accumulate(items))
                    except torch.OutOfMemoryError:
                        for p, grad in zip(learner.parameters, kept):
                            p.grad = grad
                        gpu('empty_cache')
                        if len(items) > 1:  # Too large together: one by one.
                            todo = [[item] for item in items] + todo
                        elif len(items[0]['members']) > 1:  # Too large as a tree: its sequences one by one.
                            todo = [[single] for s, _ in items[0]['members'] for single in pack([s], 0)] + todo
                        else:
                            skipped.append(len(items[0]['tokens']))
                    del kept
                reply(dict(sequences=sum(s['sequences'] for s in done), forward_passes=len(done),
                           oom_sequence_tokens=skipped, tokens=sum(s['tokens'] for s in done),
                           peak_bytes=gpu('max_memory_allocated')))
            elif op == 'accumulate_offpolicy':  # --lmbda < 1: teacher trajectories, weighted NLL (offpolicy.py).
                stats = {}
                # `coefficient`: this call is one source; its episodes (weight 1 each) share the coefficient.
                scale = command['coefficient'] / len(command['paths']) if command.get('coefficient') is not None else None
                before = None if scale is None or learner.off is None else [
                    None if g is None else g.clone() for g in learner.off]
                for path in command['paths']:
                    for items in batches(pack(json.loads(Path(path).read_text())['sequences'], args.pack_tokens),
                                         args.batch_tokens):
                        try:
                            merge_stats(stats, learner.accumulate_offpolicy(items, scale))
                        except torch.OutOfMemoryError:  # Its sum so far stays; this pass is lost and counted.
                            gpu('empty_cache')
                            merge_stats(stats, dict(oom_passes=1))
                if scale is not None and learner.off is not None:  # What this source adds to the update.
                    raw, factor = learner.cap_source(before, command.get('cap'))
                    stats.update(grad_norm=raw * factor, grad_norm_uncapped=raw, cap_factor=factor)
                    stats['nll_per_token'] = stats['off_nll_sum'] / stats['off_weight'] if stats.get('off_weight') else None
                    stats['episodes'] = len(command['paths'])
                reply(dict(stats, peak_bytes=gpu('max_memory_allocated')))
            elif op == 'step':
                reply(dict(learner.step(command.get('max_behavior_gap')), updates=learner.updates,
                           peak_bytes=gpu('max_memory_allocated')))
            elif op == 'reset':
                learner.reset()
                reply(dict(reset=True))
            elif op == 'probe':  # Fixed examples: how far the current weights are from the teacher on them.
                total = {}
                for path in command['paths']:
                    for item in pack(json.loads(Path(path).read_text())['sequences'], args.pack_tokens):
                        merge_stats(total, learner.probe(item))
                gpu('empty_cache')
                reply(dict(kl_per_token=total['kl_sum'] / total['tokens'], gap_per_token=total['gap_sum'] / total['tokens'],
                           tokens=total['tokens'], peak_bytes=gpu('max_memory_allocated')))
            elif op == 'adapter':
                learner.save_adapter(command['path'])
                reply(dict(saved=command['path']))
            elif op == 'checkpoint':
                learner.checkpoint(command['path'], command['extra'])
                reply(dict(saved=command['path']))
            elif op == 'rollback':  # --brake: an earlier checkpoint's weights and optimizer at a new rate.
                learner.recipe['lr'] = command['lr']
                learner.restore(Path(command['path']), optimizer=True)
                reply(dict(restored=command['path'], lr=command['lr']))
            elif op == 'load_adapter':  # A helper process: the main learner's current weights.
                learner.restore(Path(command['path']), optimizer=False)
                reply(dict(loaded=command['path']))
            elif op == 'export':  # A helper process: its accumulated gradient sum and statistics, then reset.
                learner.export(command['path'])
                reply(dict(saved=command['path']))
            elif op == 'merge':  # The main learner: add a helper's exported sums to this group's.
                learner.merge(command['path'])
                reply(dict(merged=command['path']))
            elif op == 'release':
                gpu('empty_cache')
                reply(dict(resident_bytes=gpu('memory_allocated'), reserved_bytes=gpu('memory_reserved')))
            else:
                raise ValueError('unknown command ' + op)
    finally:
        if kernels is not None:
            kernels.close()


if __name__ == '__main__':
    main()
