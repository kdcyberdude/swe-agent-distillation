"""Opt-in 32K SFT: streamed BF16 attention and FP16 frozen MLP products.

Model/adapter state and MLP boundaries remain BF16. Frozen MLP products use
FP16 accumulation with scaled incoming gradients; attention accumulates FP32.
Use the original six-GPU queue, --candidate optimized --attention-cache.
Numerical qualification and matched held-out NLL evidence are documented in
small_sft_README.md; result.precision describes stored state, not all products.
"""
import importlib.util
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
RESEARCH = HERE / 'research'
IMPLEMENTATIONS = {
    'small_sft_score_attention.py': 'small_sft50_cached_scheduled_attention.py',
    'small_sft_attention_cache23.py': 'small_sft50_stream_cache.py',
    'small_sft_mlp_replay.py': 'small_sft50_half_epilogues_scale_mlp.py',
}


def select_load(original):
    def selected(path, name):
        return original(RESEARCH / IMPLEMENTATIONS[path.name], name) if path.name in IMPLEMENTATIONS else original(path, name)
    return selected


def main():
    if '--help' not in sys.argv and '-h' not in sys.argv:
        if '--candidate' not in sys.argv or sys.argv.index('--candidate') + 1 >= len(sys.argv):
            raise ValueError('Use --candidate optimized --attention-cache')
        if sys.argv[sys.argv.index('--candidate') + 1] != 'optimized' or '--attention-cache' not in sys.argv:
            raise ValueError('Use --candidate optimized --attention-cache')
    spec = importlib.util.spec_from_file_location('small_sft_mixed_runner', HERE / 'small_sft_run.py')
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    runner.load = select_load(runner.load)
    original_write = runner.write
    def write(path, value):
        if path.name.endswith('.runner.json'):
            dependencies = set(IMPLEMENTATIONS.values()) | {
                'small_sft50_half_epilogues_scale.py', 'small_sft50_half_cached_owned.py',
                'small_sft50_precast_owned.py', 'small_sft50_splitk_fused.py',
                'small_sft50_stream_attention.py', 'small_sft50_bf16_stream_forward.py',
                'small_sft50_stream_forward.py',
            }
            value['actual_implementation_sha256'] = {str(RESEARCH / name): runner.sha(RESEARCH / name)
                                                      for name in sorted(dependencies)}
            value['actual_implementation_sha256'][str(Path(__file__))] = runner.sha(Path(__file__))
            value['compute_arithmetic'] = dict(stored_state='BF16',
                frozen_MLP='FP16 accumulation; BF16 boundaries; internal gradient scale1024',
                global_attention='BF16 operands/score packing; FP32 accumulation;2048 query rows;2 heads onSM89,1 onSM120',
                MFU_reference='Original useful work / original1124.1TF/s dense BF16 peak; no replay or padding credit')
        original_write(path, value)
    runner.write = write
    runner.main()


if __name__ == '__main__':
    main()
