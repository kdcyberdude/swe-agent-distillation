"""Tiny CPU checks of completed-row, cache and named-gradient readout gates."""
import argparse
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import resource
import tempfile
import time

STARTED = time.monotonic()
HERE = Path(__file__).parent
spec = importlib.util.spec_from_file_location('host_readout', HERE / 'sft31_host_input_cache_readout_v1.py')
reader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reader)
from safetensors.torch import save_file


def rejected(call, text):
    try:
        call()
    except ValueError as error:
        assert text in str(error), str(error)
    else:
        raise AssertionError('Required rejection absent: ' + text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    assert not reader.torch.cuda.is_initialized()
    old, _ = reader.completed(reader.HISTORICAL)
    reader.validate_rows(old, False)
    host = copy.deepcopy(old)
    for item in host['per_rank']:
        for row in item['rows']:
            cache = row['native_prepared_cache_observation']
            hits = 100 * (row['repetition'] + 1)
            cache.update(CPU_input_layout_cache_enabled=True, CPU_input_layout_scope='one_current_layer',
                CPU_input_layout_bytes=269402112, CPU_input_peak_layout_bytes=reader.LIMIT,
                CPU_input_layout_entries=4, CPU_input_layout_layer=0, CPU_input_layout_hits=hits,
                CPU_input_layout_misses=cache['native_repack_calls'] - hits,
                CPU_input_layer_evictions=119 * (row['repetition'] + 1))
    reader.validate_rows(host, True)
    failures = [
        ('CPU_input_peak_layout_bytes', reader.LIMIT + 1, 'Host input layout bound'),
        ('CPU_prepared_bytes', 1, 'Prepared GPU output CPU mirrors'),
        ('CPU_input_layout_hits', 0, 'No real host reuse'),
        ('CPU_input_layout_misses', 1, 'Host hit/miss and preparation'),
        ('no_CPU_mirror_device_index', 3, 'gpu_only mirror/device'),
    ]
    for field, value, text in failures:
        bad = copy.deepcopy(host)
        bad['per_rank'][0]['rows'][1]['native_prepared_cache_observation'][field] = value
        rejected(lambda: reader.validate_rows(bad, True), text)
    bad = copy.deepcopy(host)
    bad['per_rank'][0]['rows'][1]['optimizer_step'] = 2
    rejected(lambda: reader.validate_rows(bad, True), 'Reset/update protocol')
    with tempfile.TemporaryDirectory() as tmp:
        a, b = Path(tmp) / 'a.safetensors', Path(tmp) / 'b.safetensors'
        torch = reader.torch
        data = {'parameter_0': torch.zeros(2, 3, dtype=torch.bfloat16),
                'parameter_1': torch.ones(3, 2, dtype=torch.bfloat16)}
        names = ['layer.lora_A.weight', 'layer.lora_B.weight']
        save_file(data, str(a)); save_file(data, str(b))
        exact = reader.gradients(a, b, names)
        assert exact['exact_gradient_bytes'] and exact['relative_l2_error'] == 0
        assert exact['zero_lora_A_parameter_count'] == exact['nonzero_lora_B_parameter_count'] == [1, 1]
        expected = hashlib.sha256()
        for value in data.values():
            expected.update(value.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
        assert exact['raw_gradient_sha256'] == [expected.hexdigest()] * 2
        changed = {key: value.clone() for key, value in data.items()}
        changed['parameter_1'][0, 0] += .0078125
        save_file(changed, str(b))
        difference = reader.gradients(a, b, names)
        assert not difference['exact_gradient_bytes'] and 0 < difference['relative_l2_error'] < .02
        changed['parameter_0'][0, 0] = 1
        save_file(changed, str(b))
        rejected(lambda: reader.gradients(a, b, names), 'zero raw LoRA A gradients')
        changed['parameter_0'].zero_(); changed['parameter_1'][0, 0] = float('nan')
        save_file(changed, str(b))
        rejected(lambda: reader.gradients(a, b, names), 'Nonfinite raw adapter gradient')
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    assert peak <= reader.RSS_LIMIT and not reader.torch.cuda.is_initialized()
    report = {'status': 'PASS', 'wall_seconds': time.monotonic() - STARTED, 'peak_RSS_bytes': peak,
        'CPU_affinity': sorted(reader.os.sched_getaffinity(0)), 'math_threads': 2, 'CUDA_initialized': False,
        'reader_sha256': reader.sha(Path(reader.__file__)), 'checks_sha256': reader.sha(Path(__file__)),
        'checks': ['Actual completed historical rows/aggregate/source archives accepted',
            'Host admission accepts bounded counter snapshots; rejects cap/mirror/device/no-reuse/count/optimizer violations',
            'Tiny BF16 named gradients and stream SHA exact; reports one-step B differences without hash-only rejection',
            'Raw nonzero A and nonfinite gradients rejected; no GPU or new training data'],
        'limitations': ['Synthetic host counters test readout gates only; real candidate cache statistics remain pending.']}
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False); stream.write('\n')
    print(args.output.resolve())


if __name__ == '__main__':
    main()
