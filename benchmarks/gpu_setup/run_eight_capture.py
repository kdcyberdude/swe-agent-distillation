"""Reuse the existing owned capture lifecycle for the qualified eight/async recipe."""
from pathlib import Path
from types import FunctionType

import run_current_capture as original


def summarize(label, kind, before):
    directory = original.RESULTS / label
    # This changes the execution recipe, so the old same-source driver comparison
    # is intentionally omitted. Raw timings and counter comparisons remain saved.
    original.execute("summarize_current.py", directory, "--hardware", original.RESULTS / "patched615_pt",
                     "--observation", original.RESULTS / "stock595_real_model_v3/result.json")
    original.execute("summarize_current_metrics.py", directory / "hardware-metrics",
                     "--before", original.RESULTS / before / "hardware-metrics")


constants = list(original.main.__code__.co_consts)
if constants.count("configured_training.py") != 1:
    raise RuntimeError("Expected exactly the existing training-entry seam")
constants[constants.index("configured_training.py")] = "eight_training.py"
main = FunctionType(original.main.__code__.replace(co_consts=tuple(constants)),
                    {**vars(original), "summarize": summarize, "__file__": str(Path(__file__).resolve())},
                    original.main.__name__, original.main.__defaults__, original.main.__closure__)
main.__kwdefaults__ = original.main.__kwdefaults__


if __name__ == "__main__":
    main()
