"""Native full-context prefix-copy admission; no sampling or optimizer updates.

Observe two independent native prefills and decode the same fixed tokens from
the restored and fresh caches. A different earlier branch must not contaminate
the host prefix. All comparisons are exact; no timing here qualifies MFU.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import time
from types import FunctionType

import large_gspo_actor_prefill_probe as parent
from large_gspo_prefix_cache import copy_prefix, tensor_bytes


def compare_cache(torch, actual, expected, output):
    if len(actual.layers) != len(expected.layers):
        raise ValueError('Native prefix layer count changed')
    checked = 0
    for index, (a, b) in enumerate(zip(actual.layers, expected.layers, strict=True)):
        if (type(a) is not type(b) or a.get_seq_length() != b.get_seq_length()
                or a.get_mask_sizes(1) != b.get_mask_sizes(1)):
            raise ValueError(f'Native prefix positions/mask changed at layer{index}')
        for name in ('keys', 'values', '_sliding_window_tensor'):
            left, right = getattr(a, name, None), getattr(b, name, None)
            if left is None and right is None:
                continue
            if (left is None or right is None or left.dtype != right.dtype
                    or left.shape != right.shape):
                raise ValueError(f'Native prefix tensor geometry changed at layer{index}/{name}')
            # At most one layer tensor transfers at a time; do not make another
            # full CPU cache while retaining the expected3.18GiB prefix.
            observed = left.detach().cpu()
            if not torch.isfinite(observed).all() or not torch.equal(observed, right):
                torch.save(dict(layer=index, name=name, actual=observed, expected=right),
                           output/'prefix-first-divergence.pt')
                raise ValueError(f'Native prefix bytes changed at layer{index}/{name}')
            checked += 1
    return dict(exact=True, tensor_comparisons=checked, layers=len(actual.layers))


def probabilities(torch, actor, policy, hidden):
    logits = actor.lm_head(hidden).float().squeeze(1)
    cap = policy.config.final_logit_softcapping
    return torch.log_softmax(torch.tanh(logits / cap) * cap, dim=-1)


def compare_output(torch, actual, expected, output, name):
    value = actual.detach().cpu()
    if not torch.isfinite(value).all() or not torch.equal(value, expected):
        torch.save(dict(actual=value, expected=expected), output/(name+'-first-divergence.pt'))
        raise ValueError('Native prefix output bytes changed: '+name)
    return dict(exact=True, shape=list(value.shape))


def actor_probe(torch, plan, actor, policy, prompt, generation_cache_mode,
                prepared_path, prepared_hashes, native_marlin, audit, output,
                begin_decode, clear_decode):
    import qat_host_cache
    import large_gspo_resident
    if len(prompt) != 31488 or begin_decode is None or clear_decode is None:
        raise ValueError('Native full31488 prompt and original decode-cache lifecycle required')
    generation_cache_mode(True)
    large_gspo_resident.before_generation(plan, policy, torch, audit)
    qat_host_cache.reload(torch, native_marlin, prepared_path, prepared_hashes)
    policy.eval()
    policy.config._attn_implementation = 'sdpa'
    report = audit['prefix_copy_diagnostic'] = dict(passed=False, closed=False,
        sampled_tokens=0, optimizer_updates=0, candidate_rollout_used=False,
        performance_baseline=False, avoided_prefill_useful_flops_credited=0)

    def clear():
        clear_decode()
        native_marlin.clear_native_marlin_gpu_cache()
        torch.cuda.empty_cache()

    def prefill():
        clear()
        torch.cuda.synchronize()
        start = time.monotonic()
        states = actor.text_model(input_ids=torch.tensor([prompt], device=0), use_cache=True)
        torch.cuda.synchronize()
        report.setdefault('native_prefill_diagnostic_seconds', []).append(time.monotonic()-start)
        # Retain only the final token's hidden vector, not the full31K backing.
        hidden = states.last_hidden_state[:, -1:].clone()
        return hidden, states.past_key_values

    def decode(cache, tokens):
        records = []
        for token in tokens:
            states = actor.text_model(input_ids=torch.tensor([[token]], device=0),
                                      use_cache=True, past_key_values=cache)
            cache = states.past_key_values
            records.append(dict(hidden=states.last_hidden_state.detach().cpu(),
                logprobs=probabilities(torch, actor, policy, states.last_hidden_state).cpu()))
        return cache, records

    try:
        with torch.no_grad():
            rng_before = torch.cuda.get_rng_state().clone()
            hidden, original = prefill()
            first_hidden = hidden.cpu()
            first_logprobs = probabilities(torch, actor, policy, hidden).cpu()
            tokens = first_logprobs[0].topk(2).indices.tolist()
            report['fixed_earlier_branch'] = [tokens[0], tokens[0]]
            report['fixed_compared_branch'] = [tokens[1], tokens[0]]
            report['prompt_tokens'] = len(prompt)
            report['prefix_tensor_bytes'] = tensor_bytes(original)
            start = time.monotonic()
            saved = copy_prefix(torch, original, 'cpu')
            report['host_snapshot_seconds'] = time.monotonic()-start
            del hidden
            native_marlin.clear_native_marlin_gpu_cache()
            torch.cuda.empty_cache()
            begin_decode()
            original, discarded = decode(original, report['fixed_earlier_branch'])
            del original, discarded
            clear()

            start = time.monotonic()
            restored = copy_prefix(torch, saved, torch.device('cuda', 0))
            torch.cuda.synchronize()
            report['restore_seconds'] = time.monotonic()-start
            report['restored_prefix'] = compare_cache(torch, restored, saved, output)
            restored_hidden = first_hidden.to(device=0)
            report['restored_prefill_logprobs'] = compare_output(torch,
                probabilities(torch, actor, policy, restored_hidden), first_logprobs,
                output, 'restored-prefill-logprobs')
            del saved, restored_hidden
            begin_decode()
            restored, expected_outputs = decode(restored, report['fixed_compared_branch'])
            # Release the first CPU prefix before creating this one. There is
            # never more than one complete retained host prefix per rank.
            expected_cache = copy_prefix(torch, restored, 'cpu')
            del restored
            clear()

            hidden, fresh = prefill()
            report['independent_prefill_hidden'] = compare_output(torch, hidden, first_hidden,
                output, 'independent-prefill-hidden')
            report['independent_prefill_logprobs'] = compare_output(torch,
                probabilities(torch, actor, policy, hidden), first_logprobs,
                output, 'independent-prefill-logprobs')
            del hidden
            native_marlin.clear_native_marlin_gpu_cache()
            torch.cuda.empty_cache()
            begin_decode()
            fresh, observed_outputs = decode(fresh, report['fixed_compared_branch'])
            report['independent_decode'] = [
                {name: compare_output(torch, observed[name], expected[name], output,
                    f'decode{index}-{name}') for name in ('hidden', 'logprobs')}
                for index, (observed, expected) in enumerate(
                    zip(observed_outputs, expected_outputs, strict=True))]
            report['independent_cache'] = compare_cache(torch, fresh, expected_cache, output)
            report['cuda_rng_unchanged'] = bool(torch.equal(torch.cuda.get_rng_state(), rng_before))
            if not report['cuda_rng_unchanged']:
                raise ValueError('Deterministic cache diagnostic advanced sampling RNG')
            report['passed'] = True
    finally:
        clear()
        report['closed'] = True
        (output/'prefix-copy-checks.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')


def render_worker(source):
    changed = parent.render_worker(source)
    before = '        from large_gspo_actor_prefill_probe import actor_probe\n'
    after = '        from large_gspo_prefix_probe import actor_probe\n'
    arguments = '            prepared_path, prepared_hashes, native_marlin, result, output)\n'
    if changed.count(before) != 1 or changed.count(arguments) != 1:
        raise ValueError('Exact native actor diagnostic boundary required')
    return changed.replace(before, after, 1).replace(arguments,
        '            prepared_path, prepared_hashes, native_marlin, result, output, begin_decode, clear_decode)\n', 1)


def run(plan, output):
    if not plan.get('prefix_copy_diagnostic'):
        raise ValueError('Explicit native prefix-copy diagnostic required')
    worker = FunctionType(parent.run.__code__, {**vars(parent), 'render_worker': render_worker}, 'run')
    return worker(plan, output)


def prepare(label, operation_job, snapshot_job):
    import gpu_queue
    path = parent.prepare(label, operation_job, snapshot_job)
    directory = path.parent
    for name in (Path(__file__).name, 'large_gspo_prefix_cache.py'):
        shutil.copy2(parent.HERE/name, directory/'source'/name)
    plan_path = directory/'plan.json'
    plan = json.loads(plan_path.read_text())
    plan.update(worker=Path(__file__).name, prefix_copy_diagnostic=True, worker_seconds=720,
        sources={str(p): gpu_queue.sha(p) for p in (directory/'source').glob('*.py')})
    gpu_queue.write(plan_path, plan)
    job = json.loads(path.read_text())
    inputs = [*map(Path, job['source_sha256']), directory/'source'/Path(__file__).name,
              directory/'source/large_gspo_prefix_cache.py']
    job.update(timeout_seconds=780, source_sha256={str(p): gpu_queue.sha(p) for p in inputs})
    job['decision'] = ('Native31488 prefix-copy admission after CPU branch-isolation tests and existing actor/index '
        'admissions. No candidate attention outputs, sampling or optimization. On allsix ranks, copy one3.18GiB '
        'native prefix toCPU; mutate an earlier independent decode branch; restore the prefix and compare a '
        'different two-token branch with a second independent native full prefill. Require exact full cache '
        'tensors/positions/hidden states/vocabulary logprobs and unchanged CUDA RNG. Keep only one complete '
        'host prefix perrank (19.1GiB extra total), no second full CPU cache. Bounds720s worker/780s queue/24CPU/'
        '208GiB and existing22/28GiB allocators. Expected JSON under10MiB; first-divergence tensors under2GiB '
        'total. CPU cache tests cannot establish actual-model bytes or PCIe cost. No MFU/quality claim; '
        'any future reused prefill receives zero executed-FLOP credit. Prepared weights use checked shared '
        'snapshot reuse; all original actor controls remain.')
    gpu_queue.validate(job)
    gpu_queue.write(path, job)
    return path


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare')
    parser.add_argument('--operation-job', type=Path)
    parser.add_argument('--snapshot-job', type=Path)
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.prepare:
        print(prepare(args.prepare, args.operation_job, args.snapshot_job))
    else:
        raise SystemExit(run(json.loads(args.plan.read_text()), args.output/('rank'+os.environ['RANK'])))
