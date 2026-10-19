"""Fresh checkpoint strategy samples with paired seeds and independent boards."""
from contextlib import redirect_stdout
import io
import time

from protocol import heldout, numpy_seed, sha, write


class PairedSampler:
    """Batch independent G2 streams without changing their categorical draws.

    Installed GRPO defaults have neutral temperature/top-p/top-k transforms.
    This final logits processor samples each pair using its own generator;
    HF's following sampler receives a point mass at that selected token.
    """
    def __init__(self, torch, seeds, device):
        self.torch = torch
        self.generators = [torch.Generator(device=device).manual_seed(seed) for seed in seeds]
        self.calls = 0

    def __call__(self, input_ids, scores):
        if scores.shape[0] != 2*len(self.generators):
            raise ValueError('Fresh sampling must retain exactly two rows per independent seed')
        chosen = self.torch.cat([self.torch.multinomial(pair.softmax(-1), 1, generator=generator)
            for pair, generator in zip(scores.split(2), self.generators, strict=True)])
        self.calls += 1
        return self.torch.full_like(scores, -float('inf')).scatter_(1, chosen, 0.)


def check_cuda_rng(torch):
    probabilities = torch.tensor([[.1,.2,.3,.4],[.4,.3,.2,.1]], device='cuda')
    generator = torch.Generator(device='cuda').manual_seed(100000)
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(100000)
        expected = torch.multinomial(probabilities, 1)
        actual = torch.multinomial(probabilities, 1, generator=generator)
        exact = torch.equal(expected, actual) and torch.equal(torch.cuda.get_rng_state(), generator.get_state())
    if not exact:
        raise ValueError('Private G2 generator differs from the default seeded CUDA sampler')
    return dict(exact=True, scope='Same represented probabilities/default-vs-private CUDA categorical draw and next RNG state')


def validate_sampling(generation):
    # Transformers5.8 represents unspecified single-beam/single-return defaults
    # as None; generate resolves them to1.
    if (not generation.do_sample or generation.num_beams not in (None, 1)
            or generation.num_return_sequences not in (None, 1) or generation.temperature != 1.
            or generation.top_p != 1. or generation.top_k != 0 or generation.repetition_penalty != 1.
            or getattr(generation, 'min_p', None) is not None):
        raise ValueError('Independent paired batching requires the selected neutral notebook sampling transforms')


def score_heldout_reward(metric, validity, cheating):
    rewards = [30. if row['solved'] else -1. if row.get('timeout') else
        .2*row['moves'] if row['moves'] > 0 else -2. for row in metric['puzzles'] if 'moves' in row]
    if metric['valid_function'] and len(rewards) != 64:
        raise ValueError('Incomplete held-out execution cannot establish quality')
    return validity+cheating+(sum(rewards)/64 if rewards else 0.)


def evaluate(plan, output, model, tokenizer, scope, trainer, result):
    import numpy as np
    import torch
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    from pathlib import Path
    checkpoint = Path(plan['evaluation_checkpoint'])
    first = plan.get('evaluation_start_group', 0)
    if plan['evaluation_samples'] <= 0 or plan['evaluation_samples'] % 2 or first < 0:
        raise ValueError('Fresh evaluation requires positive complete G2 sampling groups')
    weights = checkpoint / 'adapter_model.safetensors'
    loaded = set_peft_model_state_dict(model, load_file(str(weights)))
    if loaded.unexpected_keys:
        raise ValueError('Fresh checkpoint adapter topology changed')
    model.eval()
    generation = trainer.generation_config
    validate_sampling(generation)
    inner = getattr(tokenizer, 'tokenizer', tokenizer)
    ids = inner.apply_chat_template(scope['dataset'][0]['prompt'], tokenize=True,
        add_generation_prompt=True, return_dict=False)
    result.update(evaluation_checkpoint=str(checkpoint), evaluation_checkpoint_sha256=sha(weights),
        evaluation_samples=[], evaluation_seed_start=100000+first, training_updates=0,
        evaluation_batch_groups=plan['evaluation_batch_groups'], categorical_rng_check=check_cuda_rng(torch),
        statistical_units='independent paired strategy draws;64 puzzles per strategy are correlated')
    started = time.monotonic()
    stop = first+plan['evaluation_samples']//2
    batch_groups = plan['evaluation_batch_groups']
    for batch_first in range(first, stop, batch_groups):
        groups = list(range(batch_first, min(batch_first+batch_groups, stop)))
        sampler = PairedSampler(torch, [100000+group for group in groups], 'cuda')
        input_ids = torch.tensor([ids]*(2*len(groups)), device='cuda', dtype=torch.long)
        attention_mask = torch.ones_like(input_ids)
        torch.manual_seed(100000+batch_first)
        torch.cuda.reset_peak_memory_stats()
        begin = time.monotonic()
        with torch.no_grad():
            generated = model.generate(input_ids=input_ids, attention_mask=attention_mask,
                generation_config=generation, use_cache=True, logits_processor=[sampler])
        torch.cuda.synchronize()
        if not sampler.calls:
            raise ValueError('Generation bypassed the independent paired sampler')
        sequences = generated.sequences if hasattr(generated, 'sequences') else generated
        responses = inner.batch_decode(sequences[:, len(ids):], skip_special_tokens=True)
        batch_seconds = time.monotonic()-begin
        result.setdefault('evaluation_generation_batches', []).append(dict(first_group=batch_first,
            groups=len(groups), seconds=batch_seconds, sampled_steps=sampler.calls,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved()))
        for position, group in enumerate(groups):
            seed = 100000+group
            pair = responses[2*position:2*position+2]
            completions = [[{'role': 'assistant', 'content': text}] for text in pair]
            with redirect_stdout(io.StringIO()), numpy_seed(np, seed):
                rewards = [scope[name](completions) for name in ('function_works', 'no_cheating', 'strategy_succeeds')]
                quality = heldout(scope, pair)
            for index, (text, metric) in enumerate(zip(pair, quality, strict=True)):
                result['evaluation_samples'].append(dict(group=group, sample=index, seed=seed,
                    response=text, heldout=metric, notebook_reward=sum(values[index] for values in rewards),
                    heldout_reward=score_heldout_reward(metric, rewards[0][index], rewards[1][index]),
                    heldout_mean_valid_moves=sum(row.get('moves', 0) for row in metric['puzzles'])/64,
                    sampling_batch_first_group=batch_first))
        result['evaluation_seconds'] = time.monotonic()-started
        write(output / 'result.json', result)
    result['passed'] = len(result['evaluation_samples']) == plan['evaluation_samples']
