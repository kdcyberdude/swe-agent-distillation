"""Screen the existing BF16 SFT attention provider on retained GSPO operands."""
import argparse
import json
from pathlib import Path
import statistics
import sys
import time
import traceback


def run(plan):
    output = Path('/output')
    result = dict(closed=False, passed=False, training_quality_qualified=False,
        performance_qualified=False, input=plan['input'], input_sha256=plan['input_sha256'],
        tolerances_declared_before_evaluation=dict(full_forward_relative_l2=.02,
            full_vjp_relative_l2=.03, selected_forward_fp64_relative_l2=.01,
            selected_forward_maximum_over_reference_rms=.25))
    began = time.monotonic()
    def publish():
        (output/'result.json').write_text(json.dumps(result, indent=2)+'\n')
    publish()
    try:
        import torch
        import small_sft_bmm_attention
        from optimized_attention import qualify
        sys.path.insert(0, str(Path(__file__).parent/'research'))
        import small_sft_util50_head_selected
        torch.set_num_threads(2)
        props = torch.cuda.get_device_properties(0)
        assert torch.cuda.device_count() == 1 and str(props.uuid).lower().removeprefix('gpu-') == plan['uuid'].lower().removeprefix('gpu-')
        result.update(device=props.name, uuid=str(props.uuid))
        retained = torch.load(plan['input'], map_location='cpu', weights_only=True)
        assert retained['actual_nonzero_learner_gradient'] and not retained['local'] and retained['scale'] == 1.
        q, k, v = [retained[n].to('cuda').requires_grad_() for n in ('query', 'key', 'value')]
        incoming = retained['incoming'].to('cuda')
        del retained
        selected = small_sft_util50_head_selected.create(torch, enabled=True)
        result['actual_prefix_fp64_gate'] = qualify(torch, q, k, v, incoming, False,
            (None, selected), output, 'stream-prefix')
        assert result['actual_prefix_fp64_gate']['incoming_nonzero']

        class Baseline(torch.autograd.Function):
            @staticmethod
            def forward(ctx, query, key, value):
                value_out, lse, *_ = torch.ops.aten._efficient_attention_forward(
                    query, key, value, None, None, None, None, None, 0., 1, True, scale=1.)
                ctx.save_for_backward(query, key, value, value_out, lse)
                return value_out
            @staticmethod
            def backward(ctx, gradient):
                return small_sft_bmm_attention._vjp(torch, gradient, *ctx.saved_tensors)

        def native(query, key, value):
            def repeat(tensor):
                batch, heads, length, dim = tensor.shape
                return tensor[:, :, None].expand(batch, heads, 8, length, dim).reshape(
                    batch, heads*8, length, dim).transpose(1, 2)
            return Baseline.apply(query.transpose(1, 2), repeat(key), repeat(value))

        def evaluate(operation):
            primal = operation(q, k, v)
            gradients = torch.autograd.grad(primal, (q, k, v), incoming)
            return primal.detach(), *gradients

        control, candidate = evaluate(native), evaluate(selected)
        comparisons = []
        for name, actual, expected in zip(('forward', 'query_vjp', 'key_vjp', 'value_vjp'), candidate, control, strict=True):
            a, b = actual.float(), expected.float()
            error = a-b
            norm = float(b.norm())
            relative = float(error.norm())/max(norm, 1e-30)
            finite = bool(torch.isfinite(a).all() and torch.isfinite(b).all())
            limit = .02 if name == 'forward' else .03
            comparisons.append(dict(name=name, native_norm=norm, relative_l2=relative,
                maximum_absolute=float(error.abs().max()), finite=finite,
                passed=finite and norm > 0 and relative <= limit))
        positions = [0, 511, 512, 513, q.shape[2]//2, q.shape[2]-1]
        references = []
        for position in positions:
            rq = q[:, :, position:position+1].detach().cpu().double()
            rk, rv = [t[:, :, :position+1].detach().cpu().double() for t in (k, v)]
            references.append((rq@rk.transpose(-1, -2)).softmax(-1)@rv)
        reference = torch.cat(references, 2).transpose(1, 2)
        selected_checks = []
        for name, values in [('native', control), ('stream', candidate)]:
            actual = values[0][:, positions].cpu().double()
            difference = actual-reference
            relative = float(difference.norm())/max(float(reference.norm()), 1e-30)
            maximum = float(difference.abs().max())/max(float(reference.square().mean().sqrt()), 1e-30)
            selected_checks.append(dict(provider=name, relative_l2=relative,
                maximum_over_reference_rms=maximum, passed=relative <= .01 and maximum <= .25))
        torch.save(dict(native=[t.cpu() for t in control], candidate=[t.cpu() for t in candidate],
            selected_rows=positions, reference=reference, comparisons=comparisons,
            selected_fp64=selected_checks), output/'full-forward-vjp.pt')
        result.update(full_comparisons=comparisons, selected_forward_fp64=selected_checks)
        publish()
        assert all(r['passed'] for r in comparisons+selected_checks), 'Actual full attention numerical gate failed'
        del control, candidate, a, b, error
        timing = {}
        for name, operation in [('native_bmm', native), ('stream', selected)]:
            for _ in range(2):
                evaluate(operation)
            torch.cuda.synchronize()
            samples = []
            for _ in range(5):
                start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                values = evaluate(operation)
                stop.record()
                stop.synchronize()
                samples.append(start.elapsed_time(stop))
                del values
            timing[name] = dict(cuda_ms=samples, median_ms=statistics.median(samples))
        result.update(passed=True, timing=timing, peak_allocated_bytes=torch.cuda.max_memory_allocated())
    except BaseException as error:
        result.update(error=repr(error), traceback=traceback.format_exc())
    finally:
        result.update(closed=True, seconds=time.monotonic()-began)
        publish()
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    args = parser.parse_args()
    raise SystemExit(run(json.loads(args.plan.read_text())))
