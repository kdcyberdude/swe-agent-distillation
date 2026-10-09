"""CPU-only actual import/alias admission checks for both fresh entry modes."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import threading
import time

HERE = Path(__file__).parent
ENTRY = HERE / 'sft31_gate_up_sft_entry_v1.py'


def check(mode):
    import torch
    torch.set_num_threads(2)
    started = time.monotonic()
    def guard():
        while True:
            rss = int(next(x.split()[1] for x in Path('/proc/self/status').read_text().splitlines() if x.startswith('VmRSS:'))) * 1024
            if rss > 2 * 2**30 or time.monotonic() - started > 110:
                os._exit(86)
            time.sleep(.05)
    threading.Thread(target=guard, daemon=True).start()
    spec = importlib.util.spec_from_file_location('entry_check', ENTRY)
    entry = importlib.util.module_from_spec(spec); spec.loader.exec_module(entry)
    with tempfile.TemporaryDirectory(prefix='gate-up-entry-CPU-') as temp:
        output = Path(temp)
        native, selected = entry.install(mode, output)
        assert native._CPU_PREPARED_MIRROR_ENABLED
        assert not native._CPU_INPUT_LAYOUT_CACHE_ENABLED
        assert not native._GPU_GATE_UP_OUTPUT_REUSE_ENABLED
        import qat_bf16_recomputed_policy_v25 as factory
        import qat_actor_eager_native_norm_forward_v2 as norm
        import qat_bf16_recomputed_policy_v22 as selector
        assert norm.clear_native_marlin_gpu_cache is native.clear_native_marlin_gpu_cache
        assert selector.select_native_marlin_base is native.select_native_marlin_base
        native.disable_native_marlin_cpu_mirror()
        native.enable_native_marlin_cpu_input_layout_cache()
        assert selected == [True]
        assert native._GPU_GATE_UP_OUTPUT_REUSE_ENABLED == (mode == 'gate_up')
        metadata = json.loads((output / 'gate-up-entry-rank0.json').read_text())
        assert metadata['norm_clear_alias_exact'] and metadata['factory_selector_alias_exact']
        assert metadata['selected_before_native_use']
        assert metadata['cache_at_admission']['CPU_prepared_bytes'] == 0
        assert not native._CPU_PREPARED_MIRROR_ENABLED
        assert native._CPU_INPUT_LAYOUT_CACHE_ENABLED
        native._GPU_GATE_UP_OUTPUT_CELL = {'CPU_mock_only': True}
        native._METRICS['GPU_gate_up_output_bytes'] = 123
        norm.clear_native_marlin_gpu_cache()
        assert native._GPU_GATE_UP_OUTPUT_CELL is None
        assert native.cache_readout()['GPU_gate_up_output_bytes'] == 0
        assert native.cache_readout()['GPU_gate_up_output_peak_bytes'] == 0
        assert not torch.cuda.is_initialized()
        assert factory.make_policy.__module__ == 'qat_bf16_recomputed_policy_v25'
        return {'mode': mode, 'status': 'PASS', 'checks': ['default mirror and cache/reuse off', 'actual factory25 import', 'norm clear alias bound to draft', 'factory native selector bound to draft', 'original gpu_only and host-layout admission', 'reuse selected only for gate_up', 'selection before native use exactly once', 'original norm clear empties mocked reuse cell', 'CUDA not initialized'], 'admission': metadata, 'CPU_RSS_peak_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024, 'wall_seconds': time.monotonic() - started}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['none', 'gate_up'])
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    os.sched_setaffinity(0, {28, 29})
    if args.mode:
        print(json.dumps(check(args.mode)))
    else:
        reports = [json.loads(subprocess.check_output([sys.executable, __file__, '--mode', mode], text=True, timeout=115)) for mode in ['none', 'gate_up']]
        data = {'status': 'PASS', 'fresh_process_modes': reports, 'GPU_calls': 0,
            'entry_sha256': hashlib.sha256(ENTRY.read_bytes()).hexdigest(),
            'checker_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'scope': 'Actual CPU imports/admission/cache-clear aliases only; existing component raw-array diagnostics remain the CUDA arithmetic evidence.'}
        with args.output.open('x') as f:
            json.dump(data, f, indent=2); f.write('\n')
        print(json.dumps({'status': 'PASS', 'mode_checks': [(r['mode'], len(r['checks'])) for r in reports], 'peak_RSS': max(r['CPU_RSS_peak_bytes'] for r in reports)}))
