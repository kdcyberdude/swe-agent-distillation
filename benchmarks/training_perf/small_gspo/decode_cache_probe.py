"""Actual-geometry native-versus-graphed static-cache byte canary."""
import argparse
import json
from pathlib import Path
import time
import traceback


def run(plan):
    out = Path('/output')
    result = dict(closed=False, passed=False, cases=[],
        scope='Cache launch/copy semantics only; no decoder, training-quality or performance qualification')
    began = time.monotonic()
    def publish():
        (out/'result.json').write_text(json.dumps(result, indent=2)+'\n')
    try:
        import torch
        from transformers import PretrainedConfig, StaticCache
        import decode_graph
        torch.set_num_threads(2)
        assert torch.cuda.device_count() == 1
        assert str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix('gpu-') == plan['uuid'].lower().removeprefix('gpu-')
        tensors = torch.load(plan['input'], map_location='cpu', weights_only=True)
        key, value = [tensors[n].to('cuda') for n in ('key', 'value')]
        del tensors
        config = PretrainedConfig(num_hidden_layers=35, num_kv_shared_layers=20,
            layer_types=(['sliding_attention']*4+['full_attention'])*7, sliding_window=512)
        with torch.inference_mode():
            for batch in (1, 2):
                k, v = [t if batch == 1 else torch.cat((t, t.flip(-2)), 0) for t in (key, value)]
                native = StaticCache(config=config, max_cache_len=k.shape[2]+16)
                candidate = StaticCache(config=config, max_cache_len=k.shape[2]+16)
                for cache in (native, candidate):
                    for layer in range(15):
                        dim = 512 if layer % 5 == 4 else 256
                        cache.update(k[..., :dim], v[..., :dim], layer)
                state, remove = decode_graph.sliding_decode_updates(torch, candidate)
                stream = torch.cuda.Stream()
                static_k = k[:, :, -1:].clone()
                static_v = v[:, :, -1:].clone()
                def update(cache, current_k, current_v):
                    for layer in range(15):
                        dim = 512 if layer % 5 == 4 else 256
                        cache.update(current_k[..., :dim], current_v[..., :dim], layer)
                def exact():
                    return all(torch.equal(a.keys, b.keys) and torch.equal(a.values, b.values)
                        and torch.equal(a.cumulative_length, b.cumulative_length)
                        and getattr(a, 'cumulative_length_int', None) == getattr(b, 'cumulative_length_int', None)
                        for a, b in zip(native.layers, candidate.layers, strict=True))
                graph = None
                checks = []
                try:
                    for step in range(8):
                        next_k, next_v = k[:, :, -step-1:k.shape[2]-step], v[:, :, -step-1:v.shape[2]-step]
                        update(native, next_k, next_v)
                        if step < 3:
                            current = torch.cuda.current_stream()
                            stream.wait_stream(current)
                            with torch.cuda.stream(stream):
                                update(candidate, next_k, next_v)
                            current.wait_stream(stream)
                        else:
                            static_k.copy_(next_k)
                            static_v.copy_(next_v)
                            if graph is None:
                                torch.cuda.synchronize()
                                graph = torch.cuda.CUDAGraph()
                                with torch.cuda.graph(graph, stream=stream):
                                    update(candidate, static_k, static_v)
                            else:
                                decode_graph.advance_host_lengths(candidate)
                            graph.replay()
                        torch.cuda.synchronize()
                        passed = exact()
                        checks.append(dict(step=step, cache_bytes_and_lengths_exact=passed))
                        if not passed:
                            torch.save(dict(native=decode_graph.snapshot(native), candidate=decode_graph.snapshot(candidate)),
                                out/f'cache-mismatch-batch{batch}-step{step}.pt')
                            raise ValueError('Graphed static cache differs from native')
                    result['cases'].append(dict(batch=batch, prefix_tokens=k.shape[2], checks=checks, passed=True))
                    publish()
                finally:
                    torch.cuda.synchronize()
                    graph = None
                    remove()
                del native, candidate, k, v, static_k, static_v
        result['passed'] = len(result['cases']) == 2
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
