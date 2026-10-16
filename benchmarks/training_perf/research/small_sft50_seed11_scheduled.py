"""Matched seed11 initialization on the unchanged maintained BMM SFT loop."""
import importlib.util
from pathlib import Path
from types import FunctionType

HERE = Path(__file__).resolve().parent


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    runner = load(HERE.parent / 'small_sft_run.py', 'sft30_seed11_runner')
    original = runner.load
    def selected(path, name):
        choices={'small_sft_score_attention.py':'small_sft50_cached_scheduled_attention.py','small_sft_attention_cache23.py':'small_sft50_stream_cache.py','small_sft_mlp_replay.py':'small_sft50_half_epilogues_scale_mlp.py'}
        module = original(HERE/choices[path.name], name) if path.name in choices else original(path, name)
        if path.name == 'sft.py':
            code = module.main.__code__
            if sum(type(value) is int and value == 7 for value in code.co_consts) != 1:
                raise ValueError('Exactly one original initialization seed required')
            constants = tuple(11 if type(value) is int and value == 7 else value for value in code.co_consts)
            module.main = FunctionType(code.replace(co_consts=constants), module.__dict__, 'main_seed11')
        return module
    runner.load = selected
    runner.main()


if __name__ == '__main__':
    main()
