"""Targeted real-wrapper flag restoration and primary-error checks; CPU only."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace


def load():
    path = Path(__file__).with_name(Path(__file__).name.replace("proof-v1", "candidate-v1"))
    spec = importlib.util.spec_from_file_location("owned_empty_fill_candidate", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Setting:
    def __init__(self, initial, fail_restore=False):
        self.value, self.initial, self.fail_restore = initial, initial, fail_restore
        self.sets = 0

    @property
    def fill_uninitialized_memory(self):
        return self.value

    @fill_uninitialized_memory.setter
    def fill_uninitialized_memory(self, value):
        self.sets += 1
        if self.fail_restore and self.sets == 2:
            raise RuntimeError("injected restoration failure")
        self.value = value


def run():
    module = load()
    checks = 0
    for initial in (False, True):
        for operation in ("forward", "vjp"):
            for fail_operation in (False, True):
                setting = Setting(initial)
                torch = SimpleNamespace(utils=SimpleNamespace(deterministic=setting))
                primary = ValueError("injected core failure")
                def function(value):
                    assert setting.fill_uninitialized_memory is False
                    if fail_operation:
                        raise primary
                    return value
                core = SimpleNamespace(flags=lambda: [True, False, False, False, False],
                    forward=function, vjp=function, ledger={"unchanged": True})
                owned = module.create(torch, core, enabled=True)
                try:
                    assert getattr(owned, operation)(17) == 17
                    assert not fail_operation
                except ValueError as error:
                    assert fail_operation and error is primary
                assert setting.fill_uninitialized_memory is initial
                assert owned.ledger is core.ledger and owned.fill_ledger["restored"] == 1
                assert owned.fill_ledger["completed"] == int(not fail_operation)
                checks += 1
    setting = Setting(True, fail_restore=True)
    torch = SimpleNamespace(utils=SimpleNamespace(deterministic=setting))
    primary = ValueError("primary remains authoritative")
    def fail():
        raise primary
    core = SimpleNamespace(flags=lambda: [True, False, False, False, False], forward=fail, vjp=fail)
    owned = module.create(torch, core, enabled=True)
    try:
        owned.forward()
    except ValueError as error:
        assert error is primary and len(owned.fill_ledger["secondary_errors"]) == 1
        checks += 1
    else:
        raise AssertionError("Primary failure suppressed")
    try:
        module.create(torch, core)
    except RuntimeError:
        checks += 1
    else:
        raise AssertionError("Default-off contract")
    print({"passed": True, "checks": checks, "framework_imports": 0, "GPU_calls": 0,
        "scope": "Real private wrapper on scalar flag/call stand-ins; no operation runner or CUDA claim"})


if __name__ == "__main__":
    run()
