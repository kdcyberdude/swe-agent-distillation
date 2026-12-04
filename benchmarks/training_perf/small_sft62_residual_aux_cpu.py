"""CPU source/selection/restoration proofs for fresh RMS verification/quality producers."""
from pathlib import Path

if __name__ == '__main__':
    original = Path(__file__).with_name('small_sft62_residual_observed_cpu.py').read_text()
    old = "str(folder/'test_small_sft62_residual_observed.py')"
    new = "str(folder/'test_small_sft62_residual_aux.py')"
    assert original.count(old) == 1
    source = original.replace(old, new, 1)
    assert source.replace(new, old, 1) == original
    source = source.replace(
        'Exact source inverse: original compressed recipe and observer/controller plus only prepared RMS binding; GPU numerical/performance evidence remains separate',
        'Exact matched17 controller/producer selection, native-control exclusion and exception restoration; GPU numerical/quality evidence remains separate')
    exec(compile(source, __file__+':CPU', 'exec'), dict(__name__='__main__', __file__=__file__))
