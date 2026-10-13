"""Default-off native PAD-tail attention operation screen; no model or training."""
import argparse
import ast
import functools
import hashlib
import json
import os
from pathlib import Path
import time
import traceback
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
UUIDS = ['GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4', 'GPU-ef79a5da-b848-4f9d-0757-fef2c475b445']
ARCHES = [(12, 0), (8, 9)]
VALID = 64
PAD = 9
WINDOW = 1024
LIMITS = {'forward_relative_L2': .02, 'gradient_relative_L2': .03}
MAX_OUTPUT = 384 * 2**20


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def native_functions(filename, names, namespace):
    """Execute only unchanged named native AST nodes, avoiding package patch side effects."""
    path = HERE / 'native' / filename
    manifest = json.loads((HERE / 'native_sources.json').read_text())
    assert digest(path) == manifest[filename]['sha256']
    tree = ast.parse(path.read_text(), filename=str(path))
    nodes = [node for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in names]
    assert len(nodes) == len(names) and {node.name for node in nodes} == set(names)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), namespace)
    return namespace


def load_routes(torch, cuda=False):
    logger = SimpleNamespace(info_once=lambda *args, **kwargs: None,
                             warning_once=lambda *args, **kwargs: None)
    hf = dict(torch=torch, logger=logger, _is_torch_xpu_available=False,
              _is_torch_npu_available=False, _is_torch_greater_or_equal_than_2_5=True,
              _is_torch_greater_or_equal_than_2_8=True)
    native_functions('sdpa_attention.py', ['repeat_kv', 'use_gqa_in_sdpa', 'sdpa_attention_forward'], hf)
    band = dict(torch=torch, F=torch.nn.functional, _MASK_CACHE={})
    native_functions('gemma4_banded_attention.py', ['_block_mask', '_mask_is_plain_band', '_banded_sdpa_core'], band)
    sliding = dict(torch=torch, os=os, functools=functools, logger=logger,
                   _ORIG_SDPA=[hf['sdpa_attention_forward']], _ENGAGED=[0],
                   _BANDED_ENGAGED=[0], _CAUSAL_ENGAGED=[0], _HAS_FA2=False,
                   _flash_attn_func=None, **{name: band[name] for name in ('_mask_is_plain_band', '_banded_sdpa_core')})
    if cuda:
        # Preserve the native importability probe, without importing Zoo's package initializer.
        tree = ast.parse((HERE / 'native/gemma4_flash_sliding.py').read_text())
        probes = [node for node in tree.body if isinstance(node, ast.Try) and any(
            isinstance(item, ast.ImportFrom) and item.module == 'flash_attn' for item in node.body)]
        assert len(probes) == 1
        exec(compile(ast.Module(body=probes, type_ignores=[]), 'native_FA2_probe', 'exec'), sliding)
    native_functions('gemma4_flash_sliding.py', ['_enabled', '_force_banded', '_sdpa_maybe_flash_sliding'], sliding)
    full = None
    state = dict(calls=0, deferred_calls=0, last=None)
    if cuda:
        from torch.nn.attention import SDPBackend, sdpa_kernel
        earned = {}
        for filename, geometry, expected in [
            ('large_SM120_reference.json', (32, 4, 12, 0), '7b100d0e69841a6b3a56238c112c253b83bcd345ee92ff36c4407026318f28d6'),
            ('large_SM89_reference.json', (32, 4, 8, 9), '49218348549020ee9f2bb99e9ce31924f220fe8e955988146785b1e891115c39')]:
            path = HERE / 'native' / filename
            assert digest(path) == expected
            evidence = json.loads(path.read_text())
            assert evidence['passed'] and evidence['closed']
            assert evidence['long_case']['passed']
            assert {row['mask'] for row in evidence['cases'] if row['backend'] == 'efficient' and row['route'] == 'repeat_KV' and row['passed']} == {'causal_flag', 'boolean_causal'}
            earned[geometry] = expected
        scope = dict(torch=torch, SDPBackend=SDPBackend, sdpa_kernel=sdpa_kernel,
                     earned=earned, state=state, original=sliding['_sdpa_maybe_flash_sliding'])
        native_functions('gemma512_attention_router_v2.py', ['routed'], scope)
        full = scope['routed']
    return full, sliding, band, state


def mask(torch, length, valid, window=None):
    positions = torch.arange(length)
    q, k = positions[:, None], positions[None, :]
    allowed = (k <= q) & (k < valid)
    if window is not None:
        allowed &= k > q - window
    return allowed[None, None]


def represented(torch, hkv, dim, seed, valid=VALID):
    generator = torch.Generator(device='cpu').manual_seed(seed)
    shape = (1, 32, valid + PAD, dim)
    q = torch.randn(shape, generator=generator).to(torch.bfloat16)
    k = torch.randn(1, hkv, valid + PAD, dim, generator=generator).to(torch.bfloat16)
    v = torch.randn(1, hkv, valid + PAD, dim, generator=generator).to(torch.bfloat16)
    incoming = torch.randn(shape, generator=generator).to(torch.bfloat16)
    incoming[:, :, valid:] = 0
    return q, k, v, incoming


def reference(torch, packet, allowed):
    q, k, v, incoming = packet
    rq, rk, rv = [value.double().requires_grad_() for value in (q, k, v)]
    groups = q.shape[1] // k.shape[1]
    scores = rq @ rk.repeat_interleave(groups, dim=1).transpose(-2, -1)
    output = scores.masked_fill(~allowed, float('-inf')).softmax(-1) @ rv.repeat_interleave(groups, dim=1)
    output.backward(incoming.double())
    return [output.detach(), rq.grad, rk.grad, rv.grad]


def tensor_hash(value):
    import torch
    return hashlib.sha256(value.detach().cpu().contiguous().view(-1).view(torch.uint8).numpy().tobytes()).hexdigest()


def errors(torch, candidate, ref):
    values = candidate.detach().cpu().double()
    finite = bool(torch.isfinite(values).all())
    if not finite:
        return dict(finite=False, passed=False)
    delta = values - ref
    rms = float(ref.square().mean().sqrt())
    norm = float(ref.square().sum().sqrt())
    scaled = delta.abs().reshape(-1) / max(rms, 1e-30)
    quantiles = torch.quantile(scaled, torch.tensor([.5, .9, .99, .999, 1.0], dtype=torch.float64)).tolist()
    largest, indices = torch.topk(scaled, 8)
    flat_values, flat_ref = values.reshape(-1), ref.reshape(-1)
    return dict(finite=True, relative_L2=float(delta.square().sum().sqrt()) / max(norm, 1e-30),
                reference_RMS=rms, absolute_over_reference_RMS_quantiles=quantiles,
                largest_outliers=[dict(flat_index=int(index), absolute_over_reference_RMS=float(size),
                                       candidate=float(flat_values[index]), reference=float(flat_ref[index]))
                                  for size, index in zip(largest, indices)])


def run(output):
    import torch
    assert os.environ['CUDA_VISIBLE_DEVICES'] == ','.join(UUIDS)
    assert os.sched_getaffinity(0) == {int(os.environ['ADMITTED_CPU'])}
    assert torch.__version__ == '2.13.0+cu130'
    assert torch.cuda.device_count() == 2
    assert all((torch.cuda.get_device_properties(i).major, torch.cuda.get_device_properties(i).minor) == ARCHES[i] for i in range(2))
    assert os.environ.get('UNSLOTH_GEMMA4_FLASH_SLIDING', '1') == '1'
    assert os.environ.get('UNSLOTH_BANDED_SDPA', '0') == '0'
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    output.mkdir(parents=True, exist_ok=False)
    began = time.monotonic()
    report = dict(schema='native_PAD_tail_attention_short_qualification_v1', passed=False, closed=False,
                  seed=3407, valid_length=VALID, padded_length=VALID + PAD,
                  preserved_indices=list(range(VALID)), padded_query_incoming_exact_zero=True,
                  scale=1.0, dropout=0.0, window=WINDOW, limits=LIMITS,
                  native_source_manifest_sha256=digest(HERE / 'native_sources.json'),
                  cases=[], references=[], torch_version=torch.__version__,
                  GPUs=[dict(uuid=UUIDS[i], name=torch.cuda.get_device_name(i), architecture=ARCHES[i]) for i in range(2)],
                  scope='FullD512 N64/73 and native slidingD256 N64/73 plus window-boundary N1041/1050 operation accuracy. No model fit, update, performance or training-quality qualification.')

    def publish():
        (output / 'result.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')

    try:
        full, sliding, band, state = load_routes(torch, cuda=True)
        report['native_FA2_importable'] = sliding['_HAS_FA2']
        module_type = type('Gemma4TextAttention', (), {})
        for name, hkv, dim, window, seed, valid in [
            ('full', 4, 512, None, 3407, VALID),
            ('sliding_short', 16, 256, WINDOW, 3407, VALID),
            ('sliding_boundary', 16, 256, WINDOW, 3407, 1041)]:
            assert time.monotonic() - began < 105
            packet = represented(torch, hkv, dim, seed, valid)
            allowed = mask(torch, valid + PAD, valid, window)
            refs = reference(torch, packet, allowed)
            assert all(bool(torch.isfinite(value).all()) for value in refs)
            assert all(torch.count_nonzero(value[:, :, valid:]).item() == 0 for value in refs[1:])
            artifact = output / (name + '_represented_and_FP64_reference.pt')
            torch.save(dict(q=packet[0], k=packet[1], v=packet[2], incoming=packet[3],
                            native_bool_mask=allowed, reference_output=refs[0],
                            reference_dq=refs[1], reference_dk=refs[2], reference_dv=refs[3],
                            seed=seed, valid=valid, padding=PAD, window=window), artifact)
            report['references'].append(dict(geometry=name, seed=seed, Hq=32, Hkv=hkv, dim=dim,
                artifact=artifact.name, bytes=artifact.stat().st_size, sha256=digest(artifact),
                inputs_sha256=[tensor_hash(value) for value in packet],
                reference_arrays_sha256=[tensor_hash(value) for value in refs], padded_gradients_exact_zero=True,
                valid=valid, padded=valid+PAD, preserved_indices=list(range(valid))))
            module = module_type()
            module.is_sliding, module.is_causal, module.training = name != 'full', True, True
            module.sliding_window, module.num_key_value_groups = window, 32 // hkv
            for device_index in range(2):
                torch.cuda.set_device(device_index)
                for route in ('native_masked_padded', 'trimmed_all_valid'):
                    assert time.monotonic() - began < 115
                    trimmed = route == 'trimmed_all_valid'
                    length = valid if trimmed else valid + PAD
                    row = dict(geometry=name, route=route, device_index=device_index, uuid=UUIDS[device_index],
                               sequence=length, Hq=32, Hkv=hkv, dim=dim, passed=False)
                    report['cases'].append(row)
                    inputs = [value[:, :, :length].contiguous().to(device_index).requires_grad_() for value in packet[:3]]
                    cotangent = packet[3][:, :, :length].contiguous().to(device_index)
                    if trimmed and window is not None and length >= window:
                        attention_mask = mask(torch, length, length, window).to(device_index)
                    else:
                        attention_mask = None if trimmed else allowed.to(device_index)
                    row['attention_mask_shape'] = list(attention_mask.shape) if attention_mask is not None else None
                    row['attention_mask_dtype'] = str(attention_mask.dtype) if attention_mask is not None else None
                    counters_before = [sliding[key][0] for key in ('_ENGAGED', '_BANDED_ENGAGED', '_CAUSAL_ENGAGED')]
                    torch.cuda.reset_peak_memory_stats(device_index)
                    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profiler:
                        result, _ = (full if name == 'full' else sliding['_sdpa_maybe_flash_sliding'])(
                            module, *inputs, attention_mask, dropout=0.0, scaling=1.0, sliding_window=window)
                        shaped = result.transpose(1, 2)
                        shaped.backward(cotangent)
                        torch.cuda.synchronize(device_index)
                    counters_after = [sliding[key][0] for key in ('_ENGAGED', '_BANDED_ENGAGED', '_CAUSAL_ENGAGED')]
                    compared = [shaped[:, :, :valid], *[value.grad[:, :, :valid] for value in inputs]]
                    row.update(errors=[errors(torch, value, ref[:, :, :valid]) for value, ref in zip(compared, refs)],
                        finite_full_output=bool(torch.isfinite(shaped).all()),
                        padded_gradients_exact_zero=trimmed or all(torch.count_nonzero(value.grad[:, :, valid:]).item() == 0 for value in inputs),
                        padded_gradients_finite=all(bool(torch.isfinite(value.grad).all()) for value in inputs),
                        nonzero_valid_gradients=all(bool(torch.count_nonzero(value.grad[:, :, :valid])) for value in inputs),
                        native_sliding_counter_delta=[a-b for a, b in zip(counters_after, counters_before)],
                        SDPA_operator_names=sorted({entry.key for entry in profiler.key_averages() if 'scaled_dot_product' in entry.key or 'flash_attn' in entry.key}),
                        max_allocated_bytes=torch.cuda.max_memory_allocated(device_index),
                        max_reserved_bytes=torch.cuda.max_memory_reserved(device_index),
                        math_backend_allowed=name != 'full')
                    if name == 'sliding_boundary':
                        row['boundary_1023_1024_errors'] = [errors(torch, value[:, :, 1023:1025], ref[:, :, 1023:1025]) for value, ref in zip(compared, refs)]
                    row['passed'] = (row['finite_full_output'] and row['padded_gradients_exact_zero']
                        and row['padded_gradients_finite'] and row['nonzero_valid_gradients']
                        and row['max_reserved_bytes'] <= 1024 * 2**20
                        and all(error['finite'] and error['relative_L2'] <= (.02 if index == 0 else .03)
                                for index, error in enumerate(row['errors'])))
                    if name == 'full':
                        row['passed'] &= any('_scaled_dot_product_efficient_attention' in item for item in row['SDPA_operator_names'])
                    else:
                        row['passed'] &= sum(row['native_sliding_counter_delta']) == (1 if trimmed else 0)
                        if name == 'sliding_boundary' and trimmed:
                            row['passed'] &= row['native_sliding_counter_delta'][2] == 0
                        if name == 'sliding_boundary':
                            row['passed'] &= all(error['finite'] and error['relative_L2'] <= (.02 if index == 0 else .03) for index, error in enumerate(row['boundary_1023_1024_errors']))
                    publish()
                    del result, shaped, inputs, cotangent, attention_mask, compared, profiler
                    torch.cuda.empty_cache()
            del packet, refs, allowed
        report['full_router_calls'] = state['calls']
        report['output_bytes'] = sum(path.stat().st_size for path in output.iterdir() if path.is_file())
        report['passed'] = len(report['cases']) == 12 and all(row['passed'] for row in report['cases']) and report['output_bytes'] < MAX_OUTPUT
    except BaseException as error:
        report.update(error=type(error).__name__ + ': ' + str(error)[:4096], traceback=traceback.format_exc()[-8192:])
    finally:
        report.update(closed=True, seconds=time.monotonic()-began)
        publish()
    print(json.dumps(dict(passed=report['passed'], result=str(output / 'result.json'))))
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.run:
        assert args.output is not None
        raise SystemExit(run(args.output))
    print('{"default_off":true,"GPU_calls":0,"model_calls":0}')
