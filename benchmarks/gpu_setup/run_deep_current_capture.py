"""Keep the existing owned lifecycle and collectors around a bounded deep trace."""
from pathlib import Path
from types import FunctionType

import run_eight_capture as existing

constants = list(existing.main.__code__.co_consts)
if constants.count("eight_training.py") != 1:
    raise RuntimeError("Expected exactly the existing training-entry seam")
constants[constants.index("eight_training.py")] = "deep_current_training.py"
main = FunctionType(existing.main.__code__.replace(co_consts=tuple(constants)),
                    {**existing.main.__globals__, "__file__": str(Path(__file__).resolve())},
                    existing.main.__name__, existing.main.__defaults__, existing.main.__closure__)
main.__kwdefaults__ = existing.main.__kwdefaults__


if __name__ == "__main__":
    main()
