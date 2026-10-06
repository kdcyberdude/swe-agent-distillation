"""Owned one global575/8767 inner attention graph diagnostic; no model/step."""
import argparse
import gc
from types import FunctionType

import kv_accumulator8767_BCB_component_v1 as ownership
import attention_inner_FW_VJP_cuda_graph_v2 as backend

ROOT, LAB, shared = ownership.ROOT, ownership.LAB, ownership.shared
Path, os, time = ownership.Path, ownership.os, ownership.time
IDENT = 'ATTENTIONINNERGRAPH5090V1'
UNIT = 'grpo-lab-attentioninnergraph5090v1.service'
OUT = LAB / 'experiments' / IDENT
CONFIG = LAB / 'configs/attention_inner_FW_VJP_graph_component_v1.json'
ORDER = ('baseline_before', 'graph', 'baseline_after')
LABELS = ('forward', 'dQ', 'dK', 'dV')
CONTRACT = {'Q': [1, 4, 575, 512], 'KV': [1, 1, 8767, 512], 'q_start': 8192,
    'k_start': 0, 'window': None, 'scaling': 1.0, 'q_dy_dtype': 'bfloat16', 'kv_dtype': 'float32',
    'seed': 32610, 'different_value_seed': 32611, 'different_value_replays': 1,
    'measured_order': list(ORDER), 'deterministic_algorithms': True, 'deterministic_warn_only': False,
    'CUBLAS_WORKSPACE_CONFIG': ':4096:8', 'bf16_reduced_precision_reduction': False,
    'capture_and_first_replay_separate_charged_setup': True, 'graph_keys': 1,
    'optimizer_steps': 0, 'full_model_loaded': False,
    'input_scope': 'One original global tail575/8767 GPU inner FW/VJP; seeded synthetic inputs, original Gemma4TextAttention scaling1.0. One different-value same-key replay; no caller/fullmodel/32k proof.'}


def preflight(path):
    manifest = shared.read_json(path)
    shared.require(manifest['id'] == IDENT and manifest['unit'] == UNIT
        and manifest['component_contract'] == CONTRACT and manifest['optimizer_steps'] == 0
        and manifest['optimizer_admission'] is False and manifest['full_model_loaded'] is False,
        'Exact one-tail optional graph diagnostic required')
    for name, digest in manifest['source_sha256'].items():
        shared.require(shared.digest(ROOT / name) == digest, 'Pinned graph component source changed: ' + name)
    shared.require(manifest['model_identity_receipt'] == str(ownership.RECEIPT.relative_to(ROOT)), 'Actual current boot receipt required')
    shared.model_identity(ownership.RECEIPT)
    expected = {**shared.read_json(ownership.CONFIG)['resource_request'], 'artifact_root': str(OUT), 'ports': [29814]}
    shared.require(manifest['resource_request'] == expected, 'Exact GPU5/4GiB CUDA/whole8GiB/2CPU/300s required')
    argv = manifest['command']; entry = argv.index(str(ROOT / 'benchmarks/.venv/bin/torchrun'))
    shared.require(argv[entry:] == [str(ROOT / 'benchmarks/.venv/bin/torchrun'), '--nnodes=1', '--nproc-per-node=1',
        '--max-restarts=0', '--master-addr=127.0.0.1', '--master-port=29814', str(Path(__file__).resolve()),
        '--manifest', str(OUT / 'manifest.json')] and 'CUDA_VISIBLE_DEVICES=5' in argv
        and 'CUBLAS_WORKSPACE_CONFIG=:4096:8' in argv, 'Exact one-rank new graph child command required')
    return manifest, None


execution_gate = FunctionType(ownership.execution_gate.__code__, {**ownership.execution_gate.__globals__, **globals()})
memory_snapshot = FunctionType(ownership.memory_snapshot.__code__, {**ownership.memory_snapshot.__globals__, 'OUT': OUT})


def inputs(seed):
    import torch
    generator = torch.Generator(device='cpu').manual_seed(seed)
    values = []
    for shape, amplitude, offset in (((1, 575, 4, 512), .125, -.03125),
            ((1, 8767, 1, 512), .25, .0625), ((1, 8767, 1, 512), .5, -.125),
            ((1, 575, 4, 512), .375, .015625)):
        value = torch.randn(shape, generator=generator, dtype=torch.bfloat16).mul_(amplitude).add_(offset).transpose(1, 2)
        values.append(value.float() if len(values) in (1, 2) else value)
    return tuple(values)


def raw_values(values):
    import torch
    expected = (tuple(CONTRACT['Q']), tuple(CONTRACT['Q']), tuple(CONTRACT['KV']), tuple(CONTRACT['KV']))
    dtypes = (torch.bfloat16, torch.bfloat16, torch.float32, torch.float32)
    shared.require(len(values) == 4 and all(tuple(value.shape) == shape and value.dtype == dtype
        for value, shape, dtype in zip(values, expected, dtypes)), 'Full original FW/BF16dQ/FP32dK/dV required')
    result = {name: value.detach().cpu().contiguous() for name, value in zip(LABELS, values)}
    shared.require(all(torch.isfinite(value).all().item() for value in result.values()), 'Nonfinite original/graph FW/VJP')
    return result


def measured(engine, values, device):
    import torch
    shared.require(torch.are_deterministic_algorithms_enabled() and not torch.is_deterministic_algorithms_warn_only_enabled()
        and torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction is False, 'Strict original COMMON required')
    torch.cuda.synchronize(device); torch.cuda.reset_peak_memory_stats(device)
    started = time.monotonic()
    result = engine.run(*values, 8192, 0, None, 1.0)
    torch.cuda.synchronize(device); elapsed = time.monotonic() - started
    timing = {'seconds': elapsed, 'peak_allocated_bytes': torch.cuda.max_memory_allocated(device),
        'peak_reserved_bytes': torch.cuda.max_memory_reserved(device), 'actual_owned_memory': memory_snapshot(),
        'scope': 'Original FW/VJP or graph API including input copies/replay/fresh exact-stride output clones; output D2H/hash/publication separate'}
    shared.require(max(timing['peak_allocated_bytes'], timing['peak_reserved_bytes']) <= 4 * 2**30, 'Actual graph component GPU4GiB cap exceeded')
    return result, timing


def checks(reference, actual):
    shared.require(set(reference) == set(actual) == set(LABELS), 'All three original VJPs and FW required')
    return {name: ownership.byte_compare(reference[name], actual[name]) for name in LABELS}


def passed(rows): return all(row['exact_equal'] and row['raw_bytes_exact'] for row in rows.values())


def run_component(path):
    manifest, _ = execution_gate(path)
    import torch
    import qat_load_probe as identities
    from qat_bf16_reduction_scope_v1 import full_precision_bf16_reduction
    from safetensors.torch import save_file
    shared.require(int(os.environ['LOCAL_RANK']) == 0 and torch.cuda.device_count() == 1, 'One actual GPU5 rank required')
    torch.cuda.set_device(0); device = torch.device('cuda', 0)
    expected = (identities.EXPECTED_GPUS[5],)
    assertion = FunctionType(identities.assert_rank_gpu_identity.__code__, {**identities.__dict__, 'EXPECTED_GPUS': expected})
    identity = FunctionType(identities.verify_rank_gpu.__code__, {**identities.__dict__, 'EXPECTED_GPUS': expected,
        'assert_rank_gpu_identity': assertion})(0)
    shared.require(torch.cuda.get_device_capability(device) == (12, 0), 'Exact GPU5 sm120 diagnostic only')
    metadata = {**identity, 'rank': 0, 'worker_pid': os.getpid(), 'worker_start_ticks':
        int(Path('/proc/self/stat').read_text().rsplit(')', 1)[1].split()[19]), 'invocation_id': os.environ['INVOCATION_ID'],
        'manifest_sha256': shared.digest(path), 'source_sha256': manifest['source_sha256'], 'contract': CONTRACT,
        'actual_compute_capability': [12, 0], 'optimizer_steps': 0}
    shared.new_json(OUT / 'rank_0_started.json', metadata)
    graph = backend.SingleInnerGraph(enabled=True); baseline = backend.SingleInnerGraph()
    active_phase = 'inputs'; setup_started = time.monotonic()
    try:
        cpu_primary, cpu_other = inputs(32610), inputs(32611)
        primary, other = tuple(v.to(device) for v in cpu_primary), tuple(v.to(device) for v in cpu_other)
        require_key = backend.previous.exact_key
        shared.require(require_key(*primary, 8192, 0, None, 1.0)[0] == require_key(*other, 8192, 0, None, 1.0)[0], 'Different-value replay must retain exact one key')
        hashes = {name: shared.tensor_sha(value) for name, value in zip(('Q', 'K', 'V', 'dy'), primary)}
        other_hashes = {name: shared.tensor_sha(value) for name, value in zip(('Q', 'K', 'V', 'dy'), other)}
        shared.require(all(hashes[name] != other_hashes[name] for name in hashes), 'Prespecified input values must genuinely differ')
        saved, runs = {}, {}
        with full_precision_bf16_reduction():
            active_phase = 'capture_and_first_replay_setup'
            warm, setup_timing = measured(graph, primary, device); del warm
            setup = {'total_seconds_since_input_setup_started': time.monotonic() - setup_started,
                'capture_first_API': setup_timing, 'graph_readout': dict(graph.readout), 'charged_separately': True}
            first_graph = None
            for name, engine in zip(ORDER, (baseline, graph, baseline)):
                active_phase = name
                actual, timing = measured(engine, primary, device)
                saved[name] = raw_values(actual)
                if name == 'graph': first_graph = actual
                target = OUT / (name + '.safetensors'); shared.require(not target.exists(), 'Create-only full raw results required')
                save_file(saved[name], str(target))
                runs[name] = {'timing': timing, 'raw_tensors': {'path': str(target), 'sha256': shared.digest(target)},
                    'tensor_sha256': {label: shared.tensor_sha(value) for label, value in saved[name].items()}}
                shared.new_json(OUT / (name + '_phase.json'), {**metadata, 'phase': name, 'input_sha256': hashes, **runs[name]})
                del actual
            active_phase = 'one_prespecified_different_value_replay'
            other_baseline, baseline_timing = measured(baseline, other, device)
            other_graph, replay_timing = measured(graph, other, device)
            alternative = {'baseline': raw_values(other_baseline), 'graph': raw_values(other_graph)}
            shared.require(any(shared.tensor_sha(saved['baseline_before'][name]) != shared.tensor_sha(alternative['baseline'][name])
                for name in LABELS), 'Different-value original output must discriminate stale graph inputs')
            alternate_links = {}
            for name, values in alternative.items():
                target = OUT / ('different_value_' + name + '.safetensors')
                shared.require(not target.exists(), 'Create-only different-value raw outputs required'); save_file(values, str(target))
                alternate_links[name] = {'path': str(target), 'sha256': shared.digest(target)}
            first_after = raw_values(first_graph)
            current = torch.cuda.current_stream(device); bound = graph._bound_execution_stream
            shared.require(current.device == bound.device and current.cuda_stream == bound.cuda_stream, 'Actual one bound execution stream required')
            comparisons = {'graph': checks(saved['baseline_before'], saved['graph']),
                'baseline_after': checks(saved['baseline_before'], saved['baseline_after']),
                'different_value_replay': checks(alternative['baseline'], alternative['graph']),
                'first_result_after_different_value_replay': checks(saved['graph'], first_after)}
            shared.require(hashes == {name: shared.tensor_sha(v) for name, v in zip(('Q', 'K', 'V', 'dy'), primary)}
                and other_hashes == {name: shared.tensor_sha(v) for name, v in zip(('Q', 'K', 'V', 'dy'), other)}, 'Graph mutated caller inputs')
            clear = graph.clear(); shared.new_json(OUT / 'graph_clear_v1.json', {**metadata, **clear})
            qualified = all(passed(rows) for rows in comparisons.values())
            shared.new_json(OUT / 'rank_0_result.json', {**metadata, 'status': 'strict_component_pass' if qualified else 'strict_component_failed',
                'strict_component_pass': qualified, 'setup': setup, 'runs': runs, 'checks': comparisons, 'input_sha256': hashes,
                'different_value': {'seed': 32611, 'input_sha256': other_hashes, 'actual_replays': 1,
                    'baseline_timing': baseline_timing, 'graph_timing': replay_timing, 'raw_tensors': alternate_links},
                'actual_bound_execution_stream': {'device': str(bound.device), 'cuda_stream': bound.cuda_stream},
                'clear': {'path': str(OUT / 'graph_clear_v1.json'), 'sha256': shared.digest(OUT / 'graph_clear_v1.json')},
                'actual_owned_memory': memory_snapshot(), 'fullmodel_or_caller_or_32k_qualified': False,
                'end_to_end_50_percent_less_elapsed_verified': False})
    except Exception:
        shared.new_json(OUT / 'rank_0_failed.json', {**metadata, 'active_phase': active_phase,
            'elapsed_since_input_setup_started': time.monotonic() - setup_started,
            'traceback': ownership.previous.traceback.format_exc()})
        raise
    finally:
        if graph._poisoned:
            shared.new_json(OUT / 'graph_poisoned_release_refused_v1.json', {**metadata,
                'unsafe_release_refused': True, 'isolated_process_exit_required': True})
        elif graph._graph is not None or graph._static: graph.clear()
        gc.collect()


run = FunctionType(ownership.run.__code__, {**ownership.run.__globals__, '_run': run_component})
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True); run(parser.parse_args().manifest)
